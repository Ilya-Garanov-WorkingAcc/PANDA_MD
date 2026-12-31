# Water roll in a graphite slit

This example reproduces the mean-profile and block fits in the PANDA CPC article. The saved profiles contain water
oxygen number densities for ten 1 ns blocks from 10 to 20 ns, with 120 bins across the slit. The metadata records the
measured pore dimensions and the three bulk-density estimates, 33.01, 33.10 and 33.11 nm⁻³. The fits below use
33.10 nm⁻³. Python 3.10 or later and the two files `roll_md_profiles.npz` and `roll_md_metadata.json` are sufficient
for the Python fit.

Run from the repository root. The article results were checked with `panda-md` 0.1.4.

```sh
python -m pip install panda-md
python examples/roll_md/fit.py
```

The Python example and the TOML file use 20 starting points per free parameter for the mean and each block.
Listing 7 fits the same profiles with the CLI defaults. In version 0.1.4, `panda fit` uses five starts per
parameter and only `panda run` exposes the setting through TOML.

```sh
panda fit examples/roll_md/roll_md_profiles.npz -g width_nm=8.269 -g length_nm=17.271 -g base_aspect_ratio=0.2969 --shape roll --rho-bulk 33.10 --blocks
```

Listing 8 uses the saved profiles and rounded dimensions in `roll.toml` and writes `examples/roll_md/result.json`.

```sh
panda run examples/roll_md/roll.toml
```

The Python example reads the measured dimensions from the JSON. The CLI and TOML use the rounded dimensions printed
in the article. The Python and TOML fits give a mean-profile angle of 115.2°, δ = 0.029 and an L₁ loss of 0.032157 at the article's
precision. The block angles have a mean of 115.5° and a sample standard deviation of 1.5°.
The CLI summary prints the standard error of the block mean (about 0.49°). The Python example prints the
sample standard deviation reported in the article.

## Rebuild the profiles from the trajectory (Listing 4)

Download the GRO structure and both XTC files separately from the
[PANDA-MD v0.1.4 GitHub release](https://github.com/Ilya-Garanov-WorkingAcc/PANDA_MD/releases/tag/v0.1.4).
Save all three files in the same directory and run the code below there.
Install the MD reader with `python -m pip install "panda-md[md]==0.1.4"`.
The two files form one continuous trajectory. The second file starts at 10 ns.
Pass the files in the order shown. No manual concatenation is required.

```python
from panda_md import SlitPore, density_profile, load_trajectory

traj = load_trajectory("graphite_decane_tip4p.gro",
                       "trajectory_0_10ns.xtc",
                       "trajectory_10_20ns.xtc")
water = "resname WATER and name OW"
pore = SlitPore.from_trajectory(
    traj, walls="resname GRAPH", liquid=water, time="10 ns"
)
profiles = density_profile(
    traj, pore, water, centering="pore", bins=120,
    start="10 ns", stop="20 ns", block="1 ns", stride=5
)
profiles.save("roll_md_profiles.npz")
```

This produces the ten 1 ns blocks used in the main fit. For the early blocks
in Figure 4, keep the same pore dimensions, change the interval to
`start="0 ns", stop="10 ns"` and save as `roll_md_profiles_early.npz`.
