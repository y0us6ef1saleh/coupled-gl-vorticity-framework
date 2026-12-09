# Superseded logs — do not use

`nl_blasius.log`, `nl_fsm.log`, `nl_fsp.log` were produced with the wrong sign for the frequency of the slaved harmonics (e^{+i n w t} instead of e^{-i n w t}); see RESULTS.md section 9 (erratum). The corrected values are in section 9 and in `results/lag_apriori_*_corrected.log`. `t_iso_INVALID_harm_label.py` carries a wrong label for the harmonic set. They are kept only for audit.
Test of the sign: `python tests/validate_harmonic_sign.py` (hsign=+1: drift 5e-4; hsign=-1: drift 8.4).
