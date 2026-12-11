# GWTC-4.0: O4a Search Sensitivity Estimates

LIGO-Virgo-KAGRA (LVK) search sensitivity estimates for quasi-circular compact binary coalescences (CBCs) during O4a.
Search sensitivity is estimated using large injection campaigns that combine simulated signals with real noise and then process the synthetic data with real searches.
Results are presented as tabular data mapping injection parameters with significance estimates assigned by searches.
Additional details about the injections and properties available from searches in low-latency are also reported.

Examples of how to use the injections with multiple thresholds are provided after the description of the files.

Additional information is available for sensitivity estimates spanning O1, O2, O3, and O4a in a separate data release.

  * [zenodo:16740128](https://zenodo.org/uploads/16740128)

We also provide reference one-sided Power Spectral Densities (PSDs) used to compute estimated optimal SNRs and hopeless SNR cuts.
These are provided separately for each detector on a month-by-month basis.

---

## File Format

We provide tabular data summarizing all properties of the injections performed during O4a.
Much more information is available about the O4a injections than the multi-run mixture models for O1-O4a in [zenodo:16740128](https://zenodo.org/uploads/16740128), including which waveform approximants were used and the reference frequencies assumed, and additional information is available from searches.
As such, the file format is slightly different than the multi-run mixture models provided for O1-O4a, although the general structure is similar.

The injection results are provided as tabular data in an HDF file, which is formatted as follows.

### Attributes

Each HDF file's root group will contain the following attributes:

  * `gps_start` [gps seconds]
    - The beginning of the injection campaign
  * `gps_end` [gps seconds]
    - The end of the injection campaign
  * `total_analysis_time` [seconds]
    - The duration of the injection set that is appropriate when computing volume-time integrals.
  * `total_analysis_time_1ifo` [seconds]
    - An estimate of the total amount of time during which either LHO or LLO were recording science-quality data.
  * `total_analysis_time_2ifo` [seconds]
    - An estimate of the total amount of time during which both LHO and LLO were recording science-quality data.
  * `total_generated`
    - The total number of injections drawn from the injected distribution. To limit the size of these files, only the parameters of injections that might be detected are recorded. 
  * `num_accepted`
    - The number of injections that were actually performed (i.e., which passed a hopeless SNR cut; see [Essick 2023](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011))
  * `searches`
    - A list of which searches provided data in O4a.
  * `date`
    - the date when the file was created.


### Tabular Data

The HDF files also contain a single dataset (`events`) with the following fields:

#### Intrinsic parameters

  * Component sasses and mass ratios
    - `mass1_source` [solar mass]
    - `mass2_source` [solar mass]
    - `mass1_detector` [solar mass]
      * detector-frame primary mass: `mass1_detector = (1+z)*mass1_source`
    - `mass2_detector` [solar mass]
      * detector-frame secondary mass: `mass1_detector = (1+z)*mass1_source`
    - `q`
      * asymmetric mass ratio: `q = mass2/mass1`
    - `eta`
      * symmetric mass ratio: `eta = mass1*mass2/(mass1+mass2)**2`
  * Component spins
    - Cartesian coordinates
      * `spin1x`
      * `spin1y`
      * `spin1z`
      * `spin2x`
      * `spin2y`
      * `spin2z`
    - Polar coordinates
      * `spin1_magnitude`
      * `spin1_polar_angle` [radians]
      * `spin1_azimuthal_angle` [radians]
      * `spin2_magnitude`
      * `spin2_polar_angle` [radians]
      * `spin2_azimuthal_angle` [radians]
  * Effective spins
    - `chi_eff`
      * effective spin aligned with the orbital angular momentum: `chi_eff = (mass1*spin1z + mass2*spin2z)/(mass1+mass2)`
    - `chi_p`
      * effective in-plane spin; see [Schmidt (2015)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.91.024043)

#### Extrinsic parameters

  * Distance to the source
    - `z` (redshift)
    - `luminosity_distance` [Mpc]
    - `dluminosity_distance_dredshift` [Mpc]
      * Derivative of the luminosity distance with respect to the redshift
  * Position on the sky
    - `right_ascension` [radians]
    - `declination` [radians]
  * Time
    - `time_geocenter` [gps seconds]
      * when the waveform passes through the center of the Earth
    - `time_H` [gps seconds]
      * relative offset between `time_geocenter` and the arrival time at LHO: `time_at_H = time_geocenter + time_H`
    - `time_L` [gps seconds]
      * relative offset between `time_geocenter` and the arrival time at LLO: `time_at_L = time_geocenter + time_L`
  * Orbital angles
    - `inclination` [radians]
    - `coa_phase` [radians]
      * orbital phase as coalescence
    - `polarization` [radians]
      * polarization angle
  * Other
    - `eccentricity`
      * orbital eccentricity (always `0.0` for quasi-circular systems)

#### Natural logarithm of draw probability densities

Units are consistent with the parameters listed above.

  * Component masses
    - `lnpdraw_mass1_source`
    - `lnpdraw_mass2_source_GIVEN_mass1_source`
      * conditioned distribution for source-frame secondary mass given the source-frame primary mass
  * Component spins
    - `lnpdraw_spin1_magnitude`
    - `lnpdraw_spin1_polar_angle`
    - `lnpdraw_spin1_azimuthal_angle`
    - `lnpdraw_spin2_magnitude`
    - `lnpdraw_spin2_polar_angle`
    - `lnpdraw_spin2_azimuthal_angle`
  * Distance to the source
    - `lnpdraw_z`
  * Position on the sky
    - `lnpdraw_right_ascension`
    - `lnpdraw_declination`
  * Time
    - `lnpdraw_time_geocenter`
      * injections are placed (semi)deterministically in time. Correspondingly, this draw probability has a constant value.
  * Orbital angles
    - `lnpdraw_inclination`
    - `lnpdraw_coa_phase`
    - `lnpdraw_polarization`
  * Other
    - `lnpdraw_eccentricity`
      * (quasi)circular injections always have `eccentricity = 0.0`. Correspondingly, this draw probability has a constant value.

#### Waveform parameters

  * Waveform generation
    - `approximant`
    - `fref` [Hz]
      * a reference frequency at which the spins and eccentricity are defined.
    - `waveform_tref` [seconds]
      * a reference time within the waveform's duration. This is used to align the waveform at geocenter at `time_geocenter`
    - `phenomxhm_mband_threshold`
      * an internal flag to turn of multi-banding within waveform generation to avoid spurious features in the frequency-domain amplitude; see [Garcia-Quiros (2020)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.102.064002)
    - `phenomxphm_mband_threshold`
      * an internal flag to turn of multi-banding within waveform generation to avoid spurious features in the frequency-domain amplitude; see [Garcia-Quiros (2020)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.102.064002)
  * Frequency array
    - `deltaf` [Hz]
      * the frequency spacing of the frequency array used to estimate the SNR
    - `waveform_flow`
      * the minimum frequency used to generate waveforms when estimating SNR
    - `waveform_fhigh`
      * the minimum frequency used to generate waveforms when estimating SNR
    - `truncate_low_frequencies`
      * an internal flag to truncate the frequency array at low frequencies when estimating the SNR
    - `truncate_high_frequencies`
      * an internal flag to truncate the frequency array at high frequencies when estimating the SNR

#### Estimated Signal-to-Noise Ratios (SNRs)

  * Estimated optimal SNRs
    - `snr_H`
    - `snr_L`
    - `snr_net`
  * Semianalytic observed SNRs; see [Essick (2023)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011)
    - `observed_snr_H`
    - `observed_snr_L`
    - `observed_snr_net`
    - `observed_phase_maximized_snr_H`
    - `observed_phase_maximized_snr_L`
    - `observed_phase_maximized_snr_net`
      * [Essick (2023)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011) recommends building semianalytic estimates based on `observed_phase_maximized_snr_net`
  * Frequency array
    - `snr_flow`
      * the minimum frequency used when integrating the waveform to estimate the SNR
    - `snr_fhigh`
      * the maximum frequency used when integrating the waveform to estimate the SNR

#### Significance estimates

  * False Alarm Rate [1/year] : default value = `inf`
    - `cwb-bbh_far`
    - `gstlal_far`
    - `mbta_far`
    - `pycbc_far`
  * Probability of astrophysical origin : default value = `0.0`
    - `cwb-bbh_p_astro`
    - `cwb-gstlal_p_astro`
    - `mbta_p_astro`
  * Search ranking statistic : default value = `nan`
    - `cwb-bbh_ranking_statistic`
    - `gstlal_ranking_statistic`
    - `mbta_ranking_statistic`
    - `pycbc_ranking_statistic`
  * Recovered SNRs : default value = `nan`
    - `cwb-bbh_rec_snr_H`
    - `cwb-bbh_rec_snr_L`
    - `cwb-bbh_rec_snr_net`
    - `gstlal_rec_snr_H`
    - `gstlal_rec_snr_L`
    - `gstlal_rec_snr_net`
    - `mbta_rec_snr_H`
    - `mbta_rec_snr_L`
    - `mbta_rec_snr_net`
    - `pycbc_rec_snr_H`
    - `pycbc_rec_snr_L`
    - `pycbc_rec_snr_net`

#### Parameters estimated by searches

Searches additionally provided reconstructions of signal parameters as available.
For templated-based searches, detector-frame masses and spins (either z-components or effective spins) are provided.
Unmodeled searches instead provide other measures of the estimated signal, such as the central frequency and bandwidth.

  * Estimated coalescence time : default value = `nan`
    - `cwb-bbh_gps_time` [gps seconds]
    - `gstlal_gps_time` [gps seconds]
    - `mbta_gps_time` [gps seconds]
    - `pycbc_gps_time` [gps seconds]
  * Estimated detector-frame component masses : default value = `nan`
    - `cwb-bbh_chirp_mass_detector` [solar mass]
    - `gstlal_mass1_detector` [solar mass]
    - `gstlal_mass2_detector` [solar mass]
    - `mbta_mass1_detector` [solar mass]
    - `mbta_mass2_detector` [solar mass]
    - `pycbc_mass1_detector` [solar mass]
    - `pycbc_mass2_detector` [solar mass]
  * Estimated spins : default value = `nan`
    - `gstlal_chi_eff`
    - `mbta_spin1z`
    - `mbta_spin2z`
    - `pycbc_spin1z`
    - `pycbc_spin2z`
  * Additional estimated parameters : default value = `nan`
    - `cwb-bbh_central_rec_time` [gps seconds]
      * the recovered central time of the signal as computed with respect to the reconstructed signal-power
    - `cwb-bbh_duration` [seconds]
    - `cwb-bbh_central_freq` [Hz]
    - `cwb-bbh_bandwidth` [Hz]

#### Mixture weights

Required to correctly construct importance-sampling sums and account for the different effective injection rates during different runs.
See [Essick (2021)](https://iopscience.iop.org/article/10.3847/2515-5172/ac2ba7) for more details.

  * `weights`
    - Weights constructed based on wall-time within each month; appropriate when using real search significances
  * `semianalytic_weights_1ifo`
    - Weights constructed based on science time when either LHO or LLO were observing within each month; appropriate when using semianalytic sensitivity estimates
  * `semianalytic_weights_2ifo`
    - Weights constructed based on science time when both LHO and LLO were observing within each month; appropriate when using semianalytic sensitivity estimates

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

    far = numpy.min([obj['events']['%s_far'%search][:] for search in obj.attrs['searches']], axis=0)

    weights = obj['events']['weights'][:]

    mass1_source = obj['events']['mass1_source'][:]
    mass2_source = obj['events']['mass2_source'][:]

    redshift = obj['events']['z'][:]

    spin1_mag = obj['events']['spin1_magnitude'][:]
    spin1_pol = obj['events']['spin1_polar_angle'][:]
    spin1_azm = obj['events']['spin1_azimuthal_angle'][:]
    spin2_mag = obj['events']['spin2_magnitude'][:]
    spin2_pol = obj['events']['spin2_polar_angle'][:]
    spin2_azm = obj['events']['spin2_azimuthal_angle'][:]

    spins = (spin1_mag, spin1_pol, spin1_azm, spin2_mag, spin2_pol, spin2_azm)

    lnprob = obj['events']['lnpdraw_mass1_source'] \
        + obj['events']['lnpdraw_mass2_source_GIVEN_mass1_source'] \
        + obj['events']['lnpdraw_z'] \
        + obj['events']['lnpdraw_spin1_magnitude'] \
        + obj['events']['lnpdraw_spin1_polar_angle'] \
        + obj['events']['lnpdraw_spin1_azimuthal_angle'] \
        + obj['events']['lnpdraw_spin2_magnitude'] \
        + obj['events']['lnpdraw_spin2_polar_angle'] \
        + obj['events']['lnpdraw_spin2_azimuthal_angle']
```

Assuming the latter, one can then compute detection probabilities as follows.
This assumes you have defined a function for a particular population model (`foo`) in terms of source-frame masses, redshift, and spins that is described by some `hyperparameters`.
It also assumes you have defined thresholds for the FAR.
A typical value is 1/year.

```
sel = (far < far_thr)
lnp = foo(mass1_source, mass2_source, redshift, *spins, **hyperparams)
pdet = numpy.sum( weights[sel] * numpy.exp(lnp[sel] - lnprob[sel]) ) / total_generated
```

If one instead wishes to compute the sensitive time-volume ("VT") with a population model (`foo`) for the masses and spins and a function (`bar`) that computes

```
bar(z) = numpy.log( (1+z)**-1 * dVc/dz )
```

where `Vc` is the comoving volume enclosed out to a redshift `z` and `dVc/dz` is its derivative, this can be done via

```
sel = (far < far_thr)
lnp = foo(mass1_source, mass2_source, *spins, **hyperparams) * bar(redshift)
vt = total_analysis_time * numpy.sum( weights[sel] * numpy.exp(lnp[sel] - lnprob[sel]) ) / total_generated
```

---

## References

  * Compact Binary Coalescence Sensitivity Estimates with Injection Campaigns during the LIGO-Virgo-KAGRA Collaborations' Fourth Observing Run, [Essick (2025)](https://arxiv.org/abs/2508.10638)
  * Semianalytic sensitivity estimates for catalogs of gravitational-wave transients, [Essick (2023)](https://journals.aps.org/prd/abstract/10.1103/PhysRevD.108.043011)
  * Constructing sensitivity estimates as mixture models, [Essick (2021)](https://iopscience.iop.org/article/10.3847/2515-5172/ac2ba7)
  * Other LVK sensitivity data products
    - [GWTC-4 O1+O2+O3+O4a](https://zenodo.org/uploads/16740128)
    - [GWTC-3 O3-only](https://zenodo.org/records/5546676)
    - [GWTC-3 O1+O2+O3](https://zenodo.org/records/5636816)
