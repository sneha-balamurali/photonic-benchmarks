# Square Particle Discrepancy Investigation

## Original observation

![Square particle array](/images/model_square_figure.svg) 

![Analytic Direct convergence graph](/outputs/factorisation/direct/analytic_2/square_convergence.png)
**Figure 1:** For a 60 × 60 nm dielectric square on a 180 nm lattice with two homogeneous layers on either side, S4 predicted slightly lower s-polarised reflectance than FMMax and MetaRCWA at 500 nm and normal incidence. The original study used analytic rectangle coefficients in S4 and a shared 96 × 96 raster in FMMax and MetaRCWA.

![Sampled Direct graph](/outputs/factorisation/direct/sampled/square_convergence.png)
**Figure 2:** The offset also appeared in Sampled Direct. At 81 identical retained harmonic pairs, S4 was about 0.0391 percentage points below both peers. 

## Hypotheses

- **Geometry sampling:** 
    - The shared raster might represent a different square area or edge profile from S4.
- **Factorisation:**
    - Even if you set the Formulations to match, it might still yield different results because the solvers construct their interface treatment separately.
- **Solver or adapter conventions:**
    - Differences in excitation or power calculation might be contributing to the discrepancy in the results.

## Uniform-layer control

### Theoretical Expectation:

The 80nm patterned layer becomes optically uniform when its particle and background have the same permittivity. The adjacent 20nm planarisation layer above has the same permittivity, so the two layers act as one 100nm film with refractive index n_1 = 1.5.

![Uniform model sampled direct](/outputs/uniform_patterned_layer/direct/sampled_1/square_convergence.png)
**Figure 3:** The control keeps the square geometry but sets both the particle and background to relative permittivity 2.25. All five formulation sweeps returned flat curves. For sampled direct, S4 and FMMax gave $R_s=0.014853150040752$, and MetaRCWA gave $R_s=0.014853150204957$ which matches the independently calculated think film reference calculated above within $2$ x $10^{-10}$ in reflectance. [Uniform Model Sampled Direct CSV](/outputs/uniform_patterned_layer/direct/sampled_1/square_convergence.csv/)

## Current interpretation

- **Inference:** 
    - Raster sampling seems to be the strongest explanation for the origianl Direct discrepancy. The two solvers (FMMax and MetaRCWA) that share the same rasterisation setting also agree closely with each other. By increasing rasterisation i.e. by increasing the real space resolution in the [config.yaml](/src/config.yaml), brings both solvers outputs close to the S4 result at the tested basis.

- **Hypothesis:**
    - Correcting the raster will reduce the offset for the vector formulations. Potentially any remaining gap may depend on how each solver constructs its interface treatment.

## Remaining uncertainties

- The pixel-centred test has been done for Direct at one basis. Its effect on Pol, Normal, and Jones needs to be tested.
- Harmonic convergence and raster convergence need to be measured independently.
- At 9 harmonics in Sampled Jones, S4 gave $R_s+T_s\approx0.999561$ and $R_p+T_p\approx1.000439$ for the lossless model. Should check. [Jones CSV](../../outputs/factorisation/jones/sampled_2/square_convergence.csv)
- I might be using S4's discretisation resolution setting wrong. Need to double check how to adjust it as I adjust the grid dimensions of fmmax and metarcwa

## Next experiments

1. Figure out how the S4 discretisation resolution setting works and then see if changing it does anything.