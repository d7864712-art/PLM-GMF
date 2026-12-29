# LLM-GMF (code name: KTGMF_LLM) — model code

Model implementations accompanying the manuscript:

> **Pretrained Language Model Enhanced Personalized Knowledge Tracing With Utilization of Educational Data**  
> Yufeng Wang, Jiaxuan Wei, Jianhua Ma, and Qun Jin

This is a **minimal model-code release**. It contains the six baseline models compared in the
experiment section and the proposed **LLM-GMF** model (implemented under its development names
`KTGMF_LLM` / `LLM-GMF`), together with the shared modules that these files import.
Datasets, precomputed prompt caches, trained weights, logs, and the full training/evaluation
pipeline are **not** included.

## Models

| Model in the paper | Implementation | Class |
|---|---|---|
| DKT | `models/DKT.py` | `DKT` |
| AKT | `models/AKT.py` | `AKT` |
| simpleKT | `models/simpleKT.py` | `SimpleKT` |
| DIMKT | `models/DIMKT.py` | `DIMKT` |
| DyGKT | `models/DyGKT.py` | `DyGKT` |
| DyGFormer | `models/DyGFormer.py` | `DyGFormer` |
| LLM-GMF | `models/KTGMF_LLM.py` | `KTGMF_LLM` |

## Supporting files (required for import)

| File | Role |
|---|---|
| `models/KTGMF.py` | Temporal-branch backbone of LLM-GMF (`KTGMF`, `KTGMF_Seq`) |
| `models/modules.py` | Time encoders and shared sequence modules |
| `models/ema2.py` | EMA-based multi-scale aggregation (MSA) block |
| `models/KANLinear.py` | KAN layer used by `models/modules.py` |
| `utils/utils.py` | Shared utilities, including `NeighborSampler` |
| `utils/DataLoader.py` | Interaction-data structures used by `utils/utils.py` |

## Quick check

```bash
pip install -r requirements.txt

python - <<'PY'
from models.DKT import DKT
from models.AKT import AKT
from models.simpleKT import SimpleKT
from models.DIMKT import DIMKT
from models.DyGKT import DyGKT
from models.DyGFormer import DyGFormer
from models.KTGMF_LLM import KTGMF_LLM
print("model imports OK")
PY
```

## Notes

- **Naming.** The paper calls the proposed model **LLM-GMF**. The implementation retains the
  development name `KTGMF_LLM` (`KTGMF_LLM.py`, class `KTGMF_LLM`), and some comments inside the
  code still say "LLM". The language branch uses a frozen **bert-base-uncased** encoder; the
  precomputed prompt/cache files are not part of this release.
- **DIMKT** expects two precomputed feature files in its constructor:
  `./processed_data/<dataset>/ml_<dataset>_node_diff.npy` and
  `./processed_data/<dataset>/ml_<dataset>_skill_diff.npy`. They are dataset-specific and are
  not included here.
- **LLM-GMF** loads its cached language representations from a directory supplied through
  `llm_cache_dir`; the cache is produced offline and is not included here.
- The six baselines and the LLM-GMF temporal branch build on the dynamic-link-classification
  setup of [DyGLib](https://github.com/yule-BUAA/DyGLib); we thank its authors.
- This release is intended for research use. If you use the code, please cite the paper above.
