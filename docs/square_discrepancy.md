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

### Thin-film reference

The particle and its background both have relative permittivity
$\varepsilon_r = 2.25$ in the zero-contrast control. The 80 nm patterned
layer and the adjacent 20 nm planarisation layer therefore act as one
uniform film of thickness $d = 100\,\mathrm{nm}$. The refractive indices
of the incident medium, film, and substrate are

$$
n_0 = 1,\qquad n_1 = 1.5,\qquad n_2 = 2.
$$

At normal incidence, the Fresnel amplitude coefficients for light
travelling from medium $i$ to medium $j$ are

$$
r_{ij} = \frac{n_i-n_j}{n_i+n_j},
\qquad
t_{ij} = \frac{2n_i}{n_i+n_j}.
$$

The round-trip phase factor in the film is

$$
z = \exp\left(\frac{4\pi i n_1 d}{\lambda_0}\right).
$$

Summing the reflected amplitudes from successive round trips gives

$$
\begin{aligned}
r &= r_{01} + t_{01}t_{10}r_{12}z
     \sum_{k=0}^{\infty}(r_{10}r_{12}z)^k \\
  &= r_{01} + \frac{t_{01}t_{10}r_{12}z}{1-r_{10}r_{12}z} \\
  &= \frac{r_{01}+r_{12}z}{1+r_{01}r_{12}z},
\end{aligned}
$$

where $r_{10}=-r_{01}$ and $t_{01}t_{10}=1-r_{01}^2$.

At $\lambda_0 = 500\,\mathrm{nm}$,

$$
r_{01} = -\frac{1}{5},
\qquad
r_{12} = -\frac{1}{7},
\qquad
z = e^{i6\pi/5}.
$$

The reference power reflectance is

$$
R_s = R_p = |r|^2
= \frac{74 + 70\cos(6\pi/5)}{1226 + 70\cos(6\pi/5)}
\approx 0.014853150040752.
$$

For the lossless stack, the reference transmittance is
$T_s = T_p = 1-R_s \approx 0.985146849959248$.

![Uniform model sampled direct](/outputs/uniform_patterned_layer/direct/sampled_1/square_convergence.png)
**Figure 3:** The control keeps the square geometry but sets both the particle and background to relative permittivity 2.25. All five formulation sweeps returned flat curves. For sampled direct, S4 and FMMax gave $R_s=0.014853150040752$, and MetaRCWA gave $R_s=0.014853150204957$ which matches the independently calculated thin film reference calculated above within $2$ x $10^{-10}$ in reflectance. [Uniform Model Sampled Direct CSV](/outputs/uniform_patterned_layer/direct/sampled_1/square_convergence.csv/)

## Real-Space Resolution

![Sampled Direct nx=ny=576](/outputs/real_space_resolution/patterned_different_perm/sampled_direct/576/square_convergence.png)
**Figure 4:** Increasing the raster decreased the seperation between the S4 and the other two solvers. For 81 retained harmonics, the difference between FMMax and S4 shrank by around 7.8 fold from 96 to 576.

## Current interpretation

- **Inference:** 
    - Raster sampling seems to be the strongest explanation for the origianl Direct discrepancy. The two solvers (FMMax and MetaRCWA) that share the same rasterisation setting also agree closely with each other. By increasing rasterisation i.e. by increasing the real space resolution in the [config.yaml](/src/config.yaml), brings both solvers outputs close to the S4 result at the tested basis.

- **Hypothesis:**
    - Correcting the raster will reduce the offset for the vector formulations. Potentially any remaining gap may depend on how each solver constructs its interface treatment.

## Remaining uncertainties

- Do proper study for pixel centre grid and check for each of the factorisation approaches.
- Harmonic convergence and raster convergence need to be measured independently.
- At 9 harmonics in Sampled Jones, S4 gave $R_s+T_s\approx0.999561$ and $R_p+T_p\approx1.000439$ for the lossless model. Should check. [Jones CSV](../../outputs/factorisation/jones/sampled_2/square_convergence.csv)
- I might be using S4's discretisation resolution setting wrong. Need to double check how to adjust it as I adjust the grid dimensions of fmmax and metarcwa

## Next experiments

1. Do study for pixel centred grid, does this produce a similar shift across all factorisation approaches?
2. Figure out how the S4 discretisation resolution setting works and then see if changing it does anything.