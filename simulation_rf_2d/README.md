# RF magnetron simulation

The RF project runs a serial, electrostatic particle-in-cell simulation with
Monte Carlo collisions. The target voltage follows the configured RF waveform.

Edit `config/hardware.yaml` and `config/simulation.yaml` to set geometry, gas,
drive and particle parameters. The checked-in configuration covers about three
RF cycles. The PIC timestep controls the field and particle update. The output
interval controls recording.

Run `notebooks/run_simulation.ipynb` in the magnetron Python environment, or
run the same simulation from the RF project directory.

```bash
PYTHONPATH=src python -m magnetron.simulation.runner --results results/pic
```

Each run saves a manifest, accepted-step checkpoint, and summary in the results
directory. Use `--steps N` to pause after N steps and `--resume` to continue in
the same directory with the original inputs. Use `--collisionless` for a
field-and-particle smoke run. To enable Ar⁺–Ar collisions, pass the documented
isotropic and backscatter cross-section JSON with `--ion-data PATH` on both the
initial run and resume. The manifest identifies the enabled collision datasets.
