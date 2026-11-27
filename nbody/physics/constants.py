from math import sqrt

G_REAL = 6.6743e-11
G = 1

MU = 1e30
AU = 149597870700                      # ~1.5e11
TU = sqrt(AU**3 / (G_REAL * MU))       # ~7 082 478 s
TU_AU = TU / AU

dt = 0.001
epsilon = 0.05                         # softening