# Delivered models

The three models whose results are in the main README (section 7, "Final results of the delivered models"), trained on
`data/samples/train_logins.csv` on 16 December 2026. Each zip is a hand-over bundle made with `export-model`: the model
files, its evaluation report and charts, its training log, a README and a `manifest.json` with the SHA-256 of every
file.

| File | Mode | Test F1 | Notes |
|---|---|---|---|
| `v20261216-173834-277d.zip` | Hybrid (IF + AE), hyperparameter search on | 0.908 | α = 0.05, τ = 0.982; the dashboard's active model; F1 0.948 on the later month |
| `v20261216-173837-bd75.zip` | Isolation Forest only | 0.849 | |
| `v20261216-173844-b25c.zip` | Autoencoder only | 0.932 | |

## Using them

```bash
cd backend && ../.venv/bin/python -m app.cli import-model ../models/v20261216-173834-277d.zip
```

or Models & evaluation → Model registry → **Import model** in the dashboard. Every file is checked against the manifest
before anything is installed, and the model is added **inactive** until someone activates it.

**What to expect.** Per-user baselines inside a model are keyed by pseudonymised user tokens, and the key that makes
those tokens is a secret of the installation that trained the model (it is not in this repository). A fresh clone has
a different key, so an imported model scores every user as new: the scores and the report are still valid for reading,
but to reproduce the numbers on your own installation, retrain (`make seed-demo`, about 20 seconds), which gives the
same configuration the same results.

Model files are Python pickles and Keras files, which can run code when loaded. Import only bundles from people you
trust; the checksums prove a file was not changed after export, not who made it.
