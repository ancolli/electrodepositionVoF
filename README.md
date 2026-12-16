# electrodepositionVoF

A Volume of Fluid (VoF)-based computational framework was developed to model the morphology during metal electrodeposition.

**Cite as:**

A.N. Colli and J. Fransaer. *Modeling complex electrodeposition morphologies with a fully coupled VoF approach*. Electrochimica Acta 556 (2026) 148033.

DOI: https://doi.org/10.1016/j.electacta.2025.148033

## Installation and compilation

The `electroDepositFlow` solver relies on the VoF implementation provided by [TwoPhaseFlow](https://github.com/DLR-RY/TwoPhaseFlow).

To install and compile the solver:

1. Download or clone the [TwoPhaseFlow repository](https://github.com/DLR-RY/TwoPhaseFlow).
2. Place the `applications/utilities/solvers/electroDepositFlow` directory inside the `solver` directory of the TwoPhaseFlow installation.
3. Compile the required TwoPhaseFlow libraries and components following the instructions provided in its README.
4. Navigate to the `electroDepositFlow` directory and compile the solver using:

   ```bash
   wmake
   ```

Make sure that the paths to the TwoPhaseFlow source libraries specified in `Make/options` correctly point to their installation directories.
