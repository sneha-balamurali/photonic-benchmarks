# Current Status

**Branch** - `s4-discrepancy`
**Last analysed commit** -  3adcc74

The working tree also contains a completed 384 x 384 Sampled Pol

## What Works

- **Square-Particle Convergence Study:**
    - S4, FMMax and MetaRCWA run the square-particle convergence study and save s and p polarised reflectance and transmittance and the corresponding formulation settings in a csv file. 
- **Plots:**
    - Plots for s polarised reflectance for each of the solvers also run.
- **Factorisation study:**
    - All five formulation combinations (analytic direct, sampled direct, sampled jones, sampled normal, sampled pol) have been completed for the original square (permittivity of the square was 4.0 and the background 2.25) and the zero-contrast square (square and background same permittivity) at a spatial resolution of nx=ny=96.

## Conclusions
- **Does Factorisation Approach Explain S4 Discrepancy?**
    - Matching factorisation approaches for each of the solvers changes the reflectance but the S4 offset persists regardless while FMMax and MetaRCWA match realtively well.
- **Uniform Patterned Limit:**
    -  The zero contrast control where the particle and background have a permittivity of 2.25 shows all three solvers to agree. 
- **Check Real Space Resolution:**
    - Raster sampling explains most of the offset to do with Direct factorisation approach.

## Open Questions
- How much of the Pol, Normal and Jones discrepancy remains after correcting the raster sampling?

## Next Steps

- Finish thin film derivation section of square discrepancy
- Check if I have been using the S4 discretisation resolution correctly and how if it changes the results if it gets changed.

## Installation limitation
`uv sync --locked` installs the locked Python dependencies. S4 is a separately installed, locally patched `1.1+benchmark.2` wheel for CPython 3.12 on Linux x86-64, linked against system OpenBLAS, FFTW, and CHOLMOD. The patch and build recipe still need to be captured and tested from a fresh clone. An exact uv sync can remove the separately installed wheel.

## Memory Limitations
WSL killed two full 576 × 576 Jones sweeps at about 13.4 GiB of resident RAM on a 15 GiB instance. MetaRCWA’s exact-Newton vector-field calculation is a likely contributor, though the kernel log doesn't identify the failing backend. Chunk size `8` completed at 384 × 384. Its memory use at 576 × 576 remains unverified.