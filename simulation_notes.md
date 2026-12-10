# Simulation Notes

## Parameters for data generation

To generate data for the needle-spotter algorithm to train/test on, we will choose $n$ parameters each with $p_i$ parameter values. 
From there we will create $\Pi_{i = 1}^n p_i$ different runs corresponding to each combination of parameters.

*Needle x-location*: Range of -5mm - 5mm starting from current position
*Needle y-location*: Range of -5mm - 5mm starting from current position
*Needle thickness*: 0.7mm - 1.2mm
*Needle angle*: 30 - 45 degrees
*Oscillation amplitude*: 0.5 - 3mm oscillation

## Simulation times + space

* *Mesh generation*: 2:40 min, 20 MB
* *Soft-body sim*: 0.18s per frame, ~110MB for ~250 frames
* *Ultrasound sim*: 40s + 0.1s per frame, 2.25MB per frame
