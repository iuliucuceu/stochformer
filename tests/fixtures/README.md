# Test fixtures

Inputs for the public tests, so a fresh clone runs them without any local run directory.

| path | what |
|---|---|
| `configs/sim/*.yaml`, `configs/train/*.yaml` | Run configs reduced to the keys that change what the code builds from them (`materialise_metadata`; `parse_checks_config` for `checks`; `parse_diagnostics_config` for the train block), plus the keys the tests read or edit. A test that loads one builds exactly the object the full config built. |
| `configs/quickstart_sim.yaml`, `configs/quickstart_train.yaml` | The README quickstart: a small noise + galaxy + SGWB dataset and a small simformer trained offline, both sized for a CPU. `test_quickstart_configs.py` parses them. |
| `orbits/orbits.h5`, `orbits/orbits_equal_arm.h5` | Keplerian and equal-arm LISA orbits (`lisaorbits`, dt 8640 s, 1.5 yr). |
| `orbits_legacy/orbits.h5` | Equal-arm orbits at dt 1e5 s under the `orbits.h5` name, as the XYZ backward-compatibility tests expect. |
| `tiny_checkpoint/` | A small trained simformer checkpoint and one observation, the network for the guided-flow and prior-guidance tests. |

A reduced config matches its full config under the edits the tests make, not under any edit: a new
test that edits a key may need keys restored (e.g. popping one bound of `schema.cosmo_bounds`, or
flipping `schema.glitch_in_theta` in `run29_glitch_explicit`, differs from the full config).

The simulator generates a missing orbit file into its orbits directory, so each orbits directory holds
every orbit kind its tests request. Tests never write here.
