# Test fixtures

`rba_sample.csv` is a small slice (all logins of 76 accounts, 6 of them account-takeover victims) of the
**Login Data Set for Risk-Based Authentication** by Stephan Wiefling, Paul René Jørgensen, Sigurd Thunem and
Luigi Lo Iacono (2022), licensed CC BY 4.0: https://zenodo.org/records/6782156 (also on Kaggle as
`dasgroup/rba-dataset`). Rows are unchanged except that the `index` column was dropped. The values are
synthesised from real login behaviour; see docs/DATASET_RBA.md. It keeps the real column names and quirks
under test (alias resolution, `-` for unknown region/city, missing RTT, True/False booleans).
