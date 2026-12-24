# Tissue deformation and ultrasound simulation

The team simulated soft-tissue deformation of a femoral region due to the mechanical agitation of an inserted needle.
The resulting deformed meshes were then used to generate simulated B-mode ultrasound images.
Both of these steps were done using the methods of [Manicka et al. (2026)](https://arxiv.org/pdf/2611.12818) which used a Stable Neo-Hookian model solved on a GPU with Vertex Block Descent for the tissue deformation, and an acoustic ray-tracing algorithm (NVIDIA raysim) for the ultrasound simulation. 

To generate training data for the CNN localization algorithm, needle position in the transverse plane $(\Delta x, \Delta y)$, needle thickness $D_n$, needle insertion angle with respect to the femur axis $\theta_n$, and agitation amplitude $A_n$ were all varied. Parameter ranges are summarized in the table below:

| Parameter | Lower Bound | Upper Bound |
|-----------|-------------|-------------|
| x (mm)    | -2.5        | 2.5         |
| y (mm)    | -4.25       | 0.75        |
| Dn (mm)   | 0.7         | 1.2         |
| θn (deg)  | 23.19       | 45          |
| An (mm)   | 0.5         | 2.0         |

These parameter ranges were then divided into 100 equally-spaced regions, and a Latin hypercube sampling scheme was used to generate 100 different parameter-value combinations.
Of these runs, 97 of the soft-body simulations converged, which were then randomly cropped 10 times each to augment data for training and testing.
The code used to run these simulations is contained in [this branch](https://github.com/MANIC022/i4h-phantom/tree/needle-insertion-test), which is private but available for sharing upon request.
Notes on how to run the software are available [here](https://github.com/MANIC022/i4h-phantom/blob/needle-insertion-test/sweeps/README.md). 

The [original examples](../02_data/examples/) contain the acquisition conventions in their README files. The simulation records time after each step. Use the CSV time and key because saved images can skip simulation steps.
