# Experiment protocol

Every research experiment must be reproducible and independently understandable.

## Required record
1. **Question:** What is being tested?
2. **Hypothesis:** What outcome is expected, and why?
3. **Mathematical setup:** Definitions, assumptions, dimensions, and equations.
4. **Data:** Source, preprocessing, sample and feature counts, and license.
5. **Methods:** Proposed method and baseline implementations.
6. **Parameters:** Hyperparameters and stopping criteria.
7. **Randomness:** Seeds and number of independent runs.
8. **Metrics:** Definitions and reasons for choosing them.
9. **Results:** Tables, plots, and run-to-run variation.
10. **Limitations:** Failure cases and confounders.
11. **Reproduction:** Exact command and software versions.

## Numerical checks
Where applicable, report relative reconstruction error, eigenpair residual, orthogonality error, condition number, runtime, memory, and sensitivity to perturbations.

## Research integrity
Do not select only favourable runs, tune baselines unfairly, or claim causation from uncontrolled comparisons. Separate exploratory from confirmatory experiments. Preserve failed experiments. Do not claim novelty without reviewing relevant prior work.

Store machine-readable results in experiment-specific directories with a README describing commands, configuration, and interpretation.
