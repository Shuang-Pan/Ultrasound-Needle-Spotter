# Simulated ultrasound

The team generated B-mode sequences from a leg simulation. A finite-element displacement field moves the tissue speckle. The renderer omits the needle and the track around it. The labels come from simulation geometry. The experiment asks whether the model can infer the moving target from tissue deformation.

See the original [simulation notes](../simulation_notes.md) for early design choices. The exported ZIPs and their metadata define the dataset used here. The simulation solver and rendering source are outside this release. Reproduction begins with the exported images.

The [original examples](../02_data/examples/) contain the acquisition conventions in their README files. The simulation records time after each step. Use the CSV time and key because saved images can skip simulation steps.
