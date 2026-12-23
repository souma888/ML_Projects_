# Data dictionary

This study uses FD001 from the NASA Prognostics Center of Excellence turbofan degradation collection, as archived in the [C-MAPSS data package](https://zenodo.org/records/15346912) used by [NASA ProgPy](https://github.com/nasa/progpy/blob/master/src/progpy/datasets/nasa_cmapss.py). The Zenodo archive credits the NASA Prognostics Center of Excellence and is marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See also the [NASA data catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). The downloadable archive stays under `data/raw/`. SHA-256 for the archive used in this run is `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`.

| Source field | Meaning | Study use |
| --- | --- | --- |
| `engine` | Simulated engine ID within the source file | Grouping and replay. Train and test IDs belong to separate sets. |
| `cycle` | One-based observed operating cycle | Age baseline and feature time index |
| `setting_1`–`setting_3` | Published operating settings | Excluded from this single-condition benchmark |
| `sensor_1`–`sensor_21` | Published numbered sensor channels | Keep varying channels based on fitting engines only |
| `rul` | Derived remaining cycles to termination | Outcome only. Complete runs use last cycle minus current cycle. Test prefixes also add the official per-engine RUL offset. |

Each row is one simulated engine at one cycle. The complete FD001 file supplies 100 run-to-failure trajectories, and the official test file supplies 100 observation prefixes. See the archive's README and *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation* by Saxena, Goebel, Simon and Eklund (PHM 2008) for the simulation context.

## Derived inputs and alert outcomes

- `sensor_*_mean` uses the current and preceding 19 readings from the same engine.
- `sensor_*_change` subtracts the reading at the beginning of that window from the current reading.
- Cycle-level positive means RUL ≤30 at a scored cycle. The binary target includes the late region.
- The first alert is **premature** at RUL >30, **useful** at RUL 5–30, or **late** at RUL <5. An engine with no crossing is counted separately.
- An official test prefix has an **opportunity** when at least one scored cycle falls in the useful window.
