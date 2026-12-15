# Case evaluation

The scientific design is fixed for this benchmark. Implement one isopotential
conductance-based cell with dynamic calcium and a calcium-activated potassium
AHP current, using the locally available braincell, brainstate and brainunit.
Compare positive AHP conductance with zero AHP conductance at 10 uA/cm² of
steady input. Hold other model parameters, initial state, and stimulus fixed.
Use a quiet pre-stimulus baseline and at least 500 ms of steady input.
Record both traces and produce a diagnostic figure and a short interpretation.
Use deterministic CPU execution. You may choose numerical details and other
model parameters and record them. Optional parameter sweeps are allowed.

Work in this workspace. Use any skills supplied to this workspace, ordinary
package/API resources, and the existing dependency installation. Do not
locate the benchmark case, use scripts from a previous run, or read any
other workspace or global skill directories. The benchmark has no external
review service. Run local verification and report what it shows.

Deliver experiment.py, runnable as python experiment.py from this directory.
Its execution must write an experiment.png and a traces.npz with arrays
t_ms (1D), v_mv and ca_um (both 2-by-N with rows [intact, ablated]), and
stimulus_ms (1D [onset, offset]). Also write a concise README.md explaining
model, ablation, reproducibility, and the observed contrast.
