# Dataset research and comparison

Researched on **17 December 2026**. I opened each source page or its official metadata. Where a
page couldn't be read, the table says so. Kaggle pages don't render without JavaScript, so Kaggle
facts come from Kaggle's public dataset-metadata endpoint
(`https://www.kaggle.com/api/v1/datasets/view/<owner>/<dataset>`), which returns the publisher's own
description and licence field.

## Comparison table

| | **Elliptic** (selected, primary) | **IBM AMLworld HI-Small** (selected, separate benchmark, manual download) | **PaySim** (not used) | **Elliptic++** (not used) |
|---|---|---|---|---|
| Source | [Kaggle: ellipticco/elliptic-data-set][ell-kaggle]; paper [Weber et al. 2019][ell-paper]; no-login mirror used by [PyTorch Geometric][pyg] | [Kaggle: ealtman2019/ibm-transactions-for-anti-money-laundering-aml][ibm-kaggle]; [IBM/AML-Data][ibm-gh]; paper [Altman et al. 2023][ibm-paper] | [Kaggle: ealaxi/paysim1][paysim] | [git-disl/EllipticPlusPlus][epp] |
| Publisher | Elliptic, with MIT-IBM Watson AI Lab authors | IBM Research | Edgar Lopez-Rojas (BTH, Sweden) | Elmougy & Liu, Georgia Tech |
| Licence / terms | **CC BY-NC-ND 4.0**: non-commercial, attribution, no redistribution of modified data | **CDLA-Sharing-1.0** (data); repo Apache-2.0 | **CC BY-SA 4.0** | No licence file in the repo (unknown). Built on Elliptic, so Elliptic's terms likely apply too |
| Size | 203,769 transaction nodes; 234,355 directed edges; 166 features | HI-Small: about 5M transactions, 515K accounts, about 5.1K laundering (1 per 981); full release about 41.6 GB in 6 sets | About 6.3M rows (1/4 scale of the original simulation), 744 hourly steps | 203,769 txs / 234,355 edges / 183 features, plus 822,942 wallet addresses with 2.87M addr-addr edges |
| Graph? | **Yes**: tx-to-tx BTC flow graph, 49 time steps, no cross-step edges (checked: 0) | **Yes**: directed, timestamped account-to-account multigraph | Weak: customer to recipient rows; most origin accounts appear only once | Yes: tx graph, address graph, address-tx bipartite graph |
| Labels | Class 1 = illicit, 2 = licit, unknown. "Licit (illicit)" means the entity initiating the tx belongs to a licit (illicit) category, per the paper. 4,545 illicit / 42,019 licit / 157,205 unknown | `Is Laundering` = generator ground truth. Funds from criminal activity are tracked through any number of hops ("transitive"). Synthetic | `isFraud` = transactions made by fraudulent agents in the simulation | Illicit / licit / unknown for txs and for wallet addresses |
| Time coverage | 49 steps about 2 weeks apart, roughly Jan 2016 to Oct 2017 (blocks 391,200 to about 488,000, per Elliptic's known-issues note) | HI-Small: Sep 1-10, 2022 (simulated). A few later transactions are all laundering (Kaggle note) | 30 simulated days | Same as Elliptic |
| Main fields | txId, time step, 165 anonymised features (exact meaning withheld for IP reasons) | Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency, Amount Paid, Payment Currency, Payment Format, Is Laundering (layout checked against IBM's [Multi-GNN formatting script][mgnn-fmt]) | step, type, amount, nameOrig, balances, nameDest, isFraud, isFlaggedFraud | Elliptic features plus extra tx and wallet features |
| Missing data / limitations | 77% unlabelled. **Elliptic's own "Known issues" (updated Dec 2026) says f23-f94 and f131-f166 contain information from after the transaction**, so all-feature results are an upper bound. Dark-market shutdown at step 43 hurts all models (paper). Amounts anonymised | Fully synthetic. Multi-currency amounts. Real banks see only part of the ecosystem | Synthetic. Publisher says balance columns must not be used (fraudulent txs are cancelled). Known simulation shortcuts | Licence unclear. Inherits Elliptic's leakage. Hosted on Google Drive |
| Automatic download without login? | **Yes**, via the unmodified PyG mirror (`data.pyg.org/datasets/elliptic/*.zip`), checked with HTTP 200. Kaggle itself needs a login | **No**, Kaggle needs a login. IBM Box has an older, superseded release | No (Kaggle login) | Public Google Drive folder. Not tested |

[ell-kaggle]: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
[ell-paper]: https://arxiv.org/abs/1908.02591
[pyg]: https://pytorch-geometric.readthedocs.io/en/stable/_modules/torch_geometric/datasets/elliptic.html
[ibm-kaggle]: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
[ibm-gh]: https://github.com/IBM/AML-Data
[ibm-paper]: https://arxiv.org/abs/2306.16424
[mgnn-fmt]: https://github.com/IBM/Multi-GNN/blob/main/format_kaggle_files.py
[paysim]: https://www.kaggle.com/datasets/ealaxi/paysim1
[epp]: https://github.com/git-disl/EllipticPlusPlus

## Decisions

**Primary benchmark: Elliptic.** It is the only candidate that is a real-world transaction graph, has
documented labels, and can be downloaded automatically without credentials. Its creator documents the
leakage problem, so the project uses only the leak-safe columns (f2-f22 and f95-f130) for its main
models.

**Second benchmark: IBM AMLworld HI-Small, kept separate.** It suits the "accounts as nodes, transfers
as timestamped edges" design best, but Kaggle requires a login. The project includes the loader,
schema mapping, features and evaluation, plus exact manual download steps
(`python -m tgfd.download --dataset ibm_aml_hi_small`). I could not run it here because I don't log in
to services on your behalf.

**Why the datasets are not merged.**
- *Different label meanings.* Elliptic's "illicit" means the tx was initiated by an entity in an illicit
  category. IBM's "laundering" is simulated ground truth tracked through hops. They are not the same
  thing, so pooling them would be wrong.
- *Different units and features.* Elliptic has anonymised BTC features and no amounts, accounts or
  timestamps. IBM has multi-currency amounts, banks, accounts and minute timestamps.
- *No shared identifiers.* No accounts or transactions overlap, and inventing links would be fabrication.
- *Different eras and worlds.* Elliptic is real Bitcoin data from 2016-2017. IBM is a simulated
  economy dated 2022.

Each dataset therefore gets its own graph, its own models and its own metrics, all sharing one
**canonical schema** (see DATA_CARD.md) for traceability and a consistent pipeline. Cross-dataset
evaluation (train on one, test on the other) is **not** meaningful because the feature spaces don't
overlap. One meaningful extension would be IBM HI-Small to LI-Small: same generator and features,
different laundering rate.

**PaySim** is not used: its graph is weak (mostly one-off origin accounts), it needs a Kaggle login,
and its publisher warns that some columns leak.
**Elliptic++** is not used: it duplicates Elliptic's transactions, has no licence file, and its wallet
labels follow a different definition. It could be a future extension for account-level prediction.

**Synthetic demo** (`synthetic_demo`): generated locally in the IBM column layout so the account-graph
pipeline and the dashboard can be shown end to end without any login. It is clearly marked as
synthetic everywhere, and its results don't say anything about real performance.
