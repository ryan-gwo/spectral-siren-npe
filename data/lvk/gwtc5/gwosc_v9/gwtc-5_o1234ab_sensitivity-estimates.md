# GWTC-5.0: Cumulative Search Sensitivity Estimates

Cumulative LIGO-Virgo-KAGRA (LVK) search sensitivity estimates for quasi-circular compact binary coalescences (CBCs) throughout the advanced detector era (O1-O4b).
Search sensitivity is estimated using large injection campaigns that combine simulated signals with real noise and then process the synthetic data with real searches.
Results are presented as tabular data mapping injection parameters with significance estimates assigned by searches.

These results represent real injections for O3, O4a, and O4b.
However, due to a lack of pre-existing injections, they also contain semianalytic sensitivity estimates for O1 and O2 (see [Essick 2023](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011)).
Examples of how to use the injections with multiple thresholds are provided after the description of the files.

Additional information is available for the O4-only injections in a separate data release.

  * [only O4a+O4b](https://zenodo.org/records/19500064)

We also provide reference one-sided Power Spectral Densities (PSDs) used to compute estimated optimal SNRs and hopeless SNR cuts.
There is a single reference PSD for each detector for O1, O2, and O3.
Reference PSDs are provided on a month-by-month basis for O4.

For concreteness, we explicitly remove any injections from O3, O4a, and O4b that do not fall within the officially defined time ranges listed below.

  * O3a : 1238166018 - 1253977218 (15:00 UTC  1 Apr 2019 - 15:00 UTC  1 Oct 2019)
  * O3b : 1256655618 - 1269363618 (15:00 UTC  1 Nov 2019 - 17:00 UTC 17 Mar 2020)
  * O4a : 1368975618 - 1389456018 (15:00 UTC 24 May 2023 - 16:00 UTC 16 Jan 2024)
  * O4b : 1396969218 - 1422118818 (15:00 UTC 10 Apr 2024 - 17:00 UTC 28 Jan 2025)

---

If you use these data products, please cite them within any publications along with Essick (2025) [arxiv](https://arxiv.org/abs/2508.10638) [PRD](https://journals.aps.org/prd/abstract/10.1103/44x3-hv3y).

```
@article{Essick:2025zed,
    author = "Essick, Reed and others",
    title = "{Compact binary coalescence sensitivity estimates with injection campaigns during the LIGO-Virgo-KAGRA Collaborations{\textquoteright} fourth observing run}",
    eprint = "2508.10638",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    doi = "10.1103/44x3-hv3y",
    journal = "Phys. Rev. D",
    volume = "112",
    number = "10",
    pages = "102001",
    year = "2025"
}
```

---

## File Format

We provide several multi-run mixture models that span O1, O2, O3, O4a, and O4b.
They are completely equivalent and only differ in the spin variables over which the draw probabilities are defined.
We provide separate files for Cartesian spin components (x, y, and z) and polar spin components (magnitude, azimuth, and pole).

Each HDF file is formatted as follows.

### Attributes

Each HDF file's root group will contain the following attributes:

  * `total_analysis_time` [seconds]
    - The duration of the injection set that is appropriate when computing volume-time integrals.
  * `total_generated`
    - The total number of injections drawn from the injected distribution. To limit the size of these files, only the parameters of injections that might be detected are recorded. 
  * `searches`
    - A list of which searches provided data in either O3 or O4a.

### Tabular Data

The HDF files also contain a single dataset (`events`) with the following fields:

#### Intrinsic parameters

  * source-frame component masses
    * `mass1_source` [solar mass]
    * `mass2_source` [solar mass]
  * spin components (either polar or Cartesian)
    * polar
      * `spin1_magnitude`
      * `spin1_polar_angle` [radians]
      * `spin1_azimuthal_angle` [radians]
      * `spin2_magnitude`
      * `spin2_polar_angle` [radians]
      * `spin2_azimuthal_angle` [radians]
    * Cartesian
      * `spin1x`
      * `spin2y`
      * `spin2z`
      * `spin2x`
      * `spin2y`
      * `spin2z`

#### Extrinsic parameters

  * `redshift`
  * `luminosity_distance` [Mpc]
  * `dluminosity_distance_dredshift` [Mpc]
    - Derivative of the luminosity distance with respect to the redshift
  * `inclination` [radians]
  * `time_geocenter` [gps seconds]

For mixtures that only include real injections, we additionally include information about the direction to the source.

  * `right_ascension` [radians]
  * `declination` [radians]

These are not included for semianalytic estimates because those estimates do not account for the detector duty cycle; see [Chen+ (2017)](https://iopscience.iop.org/article/10.3847/1538-4357/835/1/31).

#### Natural logarithm of draw probability densities

Units are consistent with the parameters listed above.

  * `lnpdraw_inclination`
  * mass, spin, and redshift with either polar or Cartesian spin components
    - `lnpdraw_mass1_source_mass2_source_redshift_spin1_magnitude_spin1_polar_angle_spin1_azimuthal_angle_spin2_magnitude_spin2_polar_angle_spin2_azimuthal_angle`
    - `lnpdraw_mass1_source_mass2_source_redshift_spin1x_spin1y_spin1z_spin2x_spin2y_spin2z`

#### Significance Measures

When appropriate, the HDF files additionally contain various ways to estimate the significance of a detection.

**SNR estimates and approximations**

  * estimated optimal SNRs computed using reference PSDs
    * `estimated_optimal_snr_H`
    * `estimated_optimal_snr_L`
    * `estimated_optimal_snr_V`
    * `estimated_optimal_snr_net`
  * semianalytic (simulated) observed network SNR : default value = `0.0`
    * `semianalytic_observed_phase_maximized_snr_net`
      - only non-zero for O1+O2 semianalytic injections
      - see [Essick (2023)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011) for more details

**Real LVK search significance estimates**

Search names are prefaced with the observing run for which that version of a search provided results (i.e., searches are upgraded between runs).
Default values are recorded for an injection whenever a search did not report an event in coincidence with that injection.
Additionally, while all searches reported False Alarm Rates (FARs) during O3 and O4, only some searches reported additional information.

  * False Alarm Rate [1/year] : default value = `inf`
    - O3 searches
      * `o3_cwb_far`
      * `o3_gstlal_far`
      * `o3_mbta_far`
      * `o3_pycbc_hyperbank_far`
      * `o3_pycbc_bbh_far`
    - O4a searches
      * `o4a_cwb-bbh_far`
      * `o4a_gstlal_far`
      * `o4a_mbta_far`
      * `o4a_pycbc_far`
    - O4b searches
      * `o4b_cwb-bbh_far`
      * `o4b_gstlal_far`
      * `o4b_mbta_far`
      * `o4b_pycbc_far`
  * Probability of astrophysical origin : default value = `0.0`
    - O3 searches
      * `o3_cwb_p_astro`
      * `o3_gstlal_p_astro`
      * `o3_mbta_p_astro`
      * `o3_pycbc_hyperbank_p_astro`
      * `o3_pycbc_bbh_p_astro`
    - O4a searches
      * `o4a_cwb-bbh_p_astro`
      * `o4a_gstlal_p_astro`
      * `o4a_mbta_p_astro`
    - O4b searches
      * `o4b_cwb-bbh_p_astro`
      * `o4b_gstlal_p_astro`
      * `o4b_mbta_p_astro`
  * Search ranking statistic : default value = `nan`
    - O3 searches
      * `o3_cwb_ranking_statistic`
      * `o3_mbta_ranking_statistic`
      * `o3_pycbc_hyperbank_ranking_statistic`
      * `o3_pycbc_bbh_ranking_statistic`
    - O4a searches
      * `o4a_cwb-bbh_ranking_statistic`
      * `o4a_gstlal_ranking_statistic`
      * `o4a_mbta_ranking_statistic`
      * `o4a_pycbc_ranking_statistic`
    - O4a searches
      * `o4b_cwb-bbh_ranking_statistic`
      * `o4b_gstlal_ranking_statistic`
      * `o4b_mbta_ranking_statistic`
      * `o4b_pycbc_ranking_statistic`

#### Mixture weights

Required to correctly construct importance-sampling sums and account for the different effective injection rates during different runs.
See [Essick (2021)](https://iopscience.iop.org/article/10.3847/2515-5172/ac2ba7) for more details.

  * `weights`

---

## Examples

Injections can be loaded within Python with short snippets like the following

```
import h5py

with h5py.File('path/to/injections.hdf', 'r') as obj:
    attrs = dict(obj.attrs.items())
    events = obj['events'][:]
```

Alternatively, if only a subset of properties are desired, analysts may be able to lower their memory footprint with snippets like the following

```
import h5py

with h5py.File('path/to/injections.hdf', 'r') as obj:
        total_generated = obj.attrs['total_generated']
        total_analysis_time = obj.attrs['total_analysis_time']

        snr = obj['events']['semianalytic_observed_phase_maximized_snr_net'][:]
        far = numpy.min([obj['events']['%s_far'%search][:] for search in obj.attrs['searches']], axis=0)

        weights = obj['events']['weights'][:]

        mass1_source = obj['events']['mass1_source'][:]
        mass2_source = obj['events']['mass2_source'][:]

        redshift = obj['events']['redshift'][:]

        spin1x = obj['events']['spin1x'][:]
        spin1y = obj['events']['spin1y'][:]
        spin1z = obj['events']['spin1z'][:]
        spin2x = obj['events']['spin2x'][:]
        spin2y = obj['events']['spin2y'][:]
        spin2z = obj['events']['spin2z'][:]

        spins = (spin1x, spin1y, spin1z, spin2x, spin2y, spin2z)

        lnprob = obj['events']['lnpdraw_mass1_source_mass2_source_redshift_spin1x_spin1y_spin1z_spin2x_spin2y_spin2z'][:]
```

Assuming the latter, one can then compute detection probabilities as follows.
This assumes you have defined a function for a particular population model (`foo`) in terms of source-frame masses, redshift, and spins that is described by some `hyperparameters`.
It also assumes you have defined thresholds for the semianalytic SNR (O1+O2 injections) and the FAR (O3+O4a injections).
Typical values are 10 (see [Essick 2023](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011)) and 1/year, respectively.

```
sel = (snr > snr_thr) | (far < far_thr)
lnp = foo(mass1_source, mass2_source, redshift, *spins, **hyperparams)
pdet = numpy.sum( weights[sel] * numpy.exp(lnp[sel] - lnprob[sel]) ) / total_generated
```

If one instead wishes to compute the sensitive time-volume ("VT") with a population model (`foo`) for the masses and spins and a function (`bar`) that computes

```
bar(z) = numpy.log( (1+z)**-1 * dVc/dz )
```

where `Vc` is the comoving volume enclosed out to a redshift `z` and `dVc/dz` is its derivative, this can be done via

```
sel = (snr > snr_thr) | (far < far_thr)
lnp = foo(mass1_source, mass2_source, *spins, **hyperparams) * bar(redshift)
vt = total_analysis_time * numpy.sum( weights[sel] * numpy.exp(lnp[sel] - lnprob[sel]) ) / total_generated
```

---

## References

  * Compact Binary Coalescence Sensitivity Estimates with Injection Campaigns during the LIGO-Virgo-KAGRA Collaborations' Fourth Observing Run, Essick (2025) [arxiv](https://arxiv.org/abs/2508.10638) [PRD](https://journals.aps.org/prd/abstract/10.1103/44x3-hv3y)
  * Semianalytic sensitivity estimates for catalogs of gravitational-wave transients, [Essick (2023)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011)
  * Constructing sensitivity estimates as mixture models, [Essick (2021)](https://iopscience.iop.org/article/10.3847/2515-5172/ac2ba7)
  * Other LVK sensitivity data products
    - [GWTC-4 O4a+O4b](https://zenodo.org/records/19500064)
    - [GWTC-4 O4a-only](https://zenodo.org/records/16740117)
    - [GWTC-3 O3-only](https://zenodo.org/records/5546676)
    - [GWTC-3 O1+O2+O3](https://zenodo.org/records/5636816)
