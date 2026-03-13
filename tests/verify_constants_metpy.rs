//! Integration tests verifying that metrust physical constants match MetPy.
//!
//! MetPy values were obtained by running:
//!   python tests/verify_constants.py          (in the metrust-py repo)
//!
//! Each constant is compared in SI base units.  The `assert_metpy` helper
//! checks agreement to a configurable number of significant figures (default 6).
//!
//! Where metrust intentionally uses a slightly different value (e.g. a rounded
//! textbook constant vs MetPy's derived-from-molecular-weight constant), the
//! test documents the discrepancy and uses a looser tolerance.

use metrust::constants;

// ---------------------------------------------------------------------------
// Helper
// ---------------------------------------------------------------------------

/// Panics if `actual` and `expected` disagree beyond `sig_figs` significant
/// figures.  For example, `sig_figs = 6` requires the relative error to be
/// below 1e-6.
fn assert_metpy(name: &str, actual: f64, expected: f64, sig_figs: u32) {
    let tol = 10.0_f64.powi(-(sig_figs as i32));
    let denom = expected.abs().max(actual.abs()).max(1e-30);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel < tol,
        "constant `{name}` differs from MetPy:\n  \
         metrust  = {actual:.15e}\n  \
         MetPy    = {expected:.15e}\n  \
         rel_err  = {rel:.4e}  (limit {tol:.0e}, {sig_figs} sig figs)",
    );
}

// ---------------------------------------------------------------------------
// MetPy reference values (SI base units, from `verify_constants.py` output)
// ---------------------------------------------------------------------------
// Naming convention: METPY_<CONSTANT>

// Earth
const METPY_EARTH_GRAVITY: f64 = 9.806649999999999e+00;
const METPY_EARTH_AVG_RADIUS: f64 = 6.371008771400000e+06;
const METPY_OMEGA: f64 = 7.292115000000000e-05;
const METPY_EARTH_MAX_DECLINATION_DEG: f64 = 2.345000000000000e+01;
const METPY_EARTH_SFC_AVG_DIST_SUN: f64 = 1.495978707000000e+11;
const METPY_EARTH_MASS: f64 = 5.972169366075844e+24;
const METPY_EARTH_ORBIT_ECCENTRICITY: f64 = 1.670000000000000e-02;
const METPY_EARTH_SOLAR_IRRADIANCE: f64 = 1.360800000000000e+03;

// Dry air
const METPY_RD: f64 = 2.870474909771846e+02;
const METPY_CP_D: f64 = 1.004666218420146e+03;
const METPY_CV_D: f64 = 7.176187274429616e+02;
const METPY_DRY_AIR_MOLECULAR_WEIGHT: f64 = 2.896546000000000e-02;
const METPY_DRY_AIR_DENSITY_STP: f64 = 1.275395968940175e+00;
const METPY_DRY_AIR_SPEC_HEAT_RATIO: f64 = 1.400000000000000e+00;
const METPY_DRY_ADIABATIC_LAPSE_RATE: f64 = 9.761102563417645e-03;

// Water / moist thermo
const METPY_RV: f64 = 4.615231157260608e+02;
const METPY_LV: f64 = 2.500840000000000e+06;
const METPY_LF: f64 = 3.337000000000000e+05;
const METPY_LS: f64 = 2.834540000000000e+06;
const METPY_WATER_MOLECULAR_WEIGHT: f64 = 1.801526800000000e-02;
const METPY_DENSITY_WATER: f64 = 9.999749500000000e+02;
const METPY_DENSITY_ICE: f64 = 9.170000000000000e+02;
const METPY_CP_L: f64 = 4.219400000000001e+03;
const METPY_CP_V: f64 = 1.860078011865639e+03;
const METPY_CP_I: f64 = 2.090000000000000e+03;
const METPY_CV_V: f64 = 1.398554896139578e+03;
const METPY_SAT_PRESSURE_0C: f64 = 6.112000000000000e+02;
const METPY_WATER_TRIPLE_POINT: f64 = 2.731600000000000e+02;
const METPY_WV_SPEC_HEAT_RATIO: f64 = 1.330000000000000e+00;

// Universal
const METPY_R: f64 = 8.314462618000000e+00;
const METPY_G_GRAV: f64 = 6.674299999999999e-11;

// Derived / dimensionless
const METPY_EPSILON: f64 = 6.219569100577033e-01;
const METPY_KAPPA: f64 = 2.857142857142856e-01;

// Reference values
const METPY_P0: f64 = 1.000000000000000e+05; // MetPy P0 = 1000 hPa = 1e5 Pa
const METPY_T0: f64 = 2.731600000000000e+02; // MetPy T0 = 273.16 K (triple point)

// ==========================================================================
// Tests: constants that match exactly or to >= 6 significant figures
// ==========================================================================

#[test]
fn earth_gravity_matches_metpy() {
    assert_metpy("EARTH_GRAVITY", constants::EARTH_GRAVITY, METPY_EARTH_GRAVITY, 10);
}

#[test]
fn omega_matches_metpy() {
    // metrust: 7.2921159e-5, MetPy: 7.2921150e-5
    // metrust carries one extra digit of precision; agree to ~6.9 sig figs.
    assert_metpy("OMEGA", constants::OMEGA, METPY_OMEGA, 6);
}

#[test]
fn earth_max_declination_matches_metpy() {
    // Both store 23.45 degrees.
    assert_metpy(
        "EARTH_MAX_DECLINATION",
        constants::EARTH_MAX_DECLINATION,
        METPY_EARTH_MAX_DECLINATION_DEG,
        10,
    );
}

#[test]
fn universal_gas_constant_matches_metpy() {
    assert_metpy("R", constants::R, METPY_R, 10);
}

#[test]
fn molecular_weight_dry_air_matches_metpy() {
    // metrust: 28.9645e-3, MetPy: 28.96546e-3
    // MetPy uses 28.96546 g/mol; metrust rounds to 28.9645.
    // Agree to ~4.5 sig figs.
    assert_metpy(
        "MOLECULAR_WEIGHT_DRY_AIR",
        constants::MOLECULAR_WEIGHT_DRY_AIR,
        METPY_DRY_AIR_MOLECULAR_WEIGHT,
        4,
    );
}

#[test]
fn molecular_weight_water_matches_metpy() {
    // metrust: 18.015e-3, MetPy: 18.015268e-3
    // Agree to ~4.8 sig figs.
    assert_metpy(
        "MOLECULAR_WEIGHT_WATER",
        constants::MOLECULAR_WEIGHT_WATER,
        METPY_WATER_MOLECULAR_WEIGHT,
        4,
    );
}

#[test]
fn density_water_matches_metpy() {
    // metrust RHO_L: 999.97, MetPy: 999.97495
    assert_metpy("RHO_L", constants::RHO_L, METPY_DENSITY_WATER, 5);
}

#[test]
fn freezing_point_vs_triple_point() {
    // MetPy T0 = 273.16 K (water triple point temperature).
    // metrust T_FREEZE = 273.15 K (ice point / standard freezing).
    // These are intentionally different physical quantities.
    // Verify metrust has the correct freezing point.
    assert_metpy("T_FREEZE", constants::T_FREEZE, 273.15, 10);
    // Document that MetPy T0 is the triple point (273.16 K), NOT the freezing point.
    let diff = (constants::T_FREEZE - METPY_T0).abs();
    assert!(
        (diff - 0.01).abs() < 1e-10,
        "T_FREEZE and MetPy T0 should differ by exactly 0.01 K"
    );
}

// ==========================================================================
// Tests: constants where metrust uses rounded textbook values that differ
// from MetPy's derived values.  These document known discrepancies.
//
// MetPy derives Rd = R / Md, Rv = R / Mw, etc. from exact molecular weights.
// metrust uses common rounded values from the literature.
// ==========================================================================

#[test]
fn earth_avg_radius_vs_metpy() {
    // metrust: 6.371229e6 m, MetPy: 6.371008771400000e6 m
    // Different source references. ~4.5 sig figs agreement.
    assert_metpy("EARTH_AVG_RADIUS", constants::EARTH_AVG_RADIUS, METPY_EARTH_AVG_RADIUS, 4);
}

#[test]
fn rd_vs_metpy() {
    // metrust: 287.058 J/(kg K)  (rounded textbook value)
    // MetPy:   287.04749... J/(kg K)  (derived as R / Md)
    // ~4.4 sig figs agreement.
    assert_metpy("RD", constants::RD, METPY_RD, 4);
}

#[test]
fn rv_vs_metpy() {
    // metrust: 461.5 J/(kg K)  (rounded)
    // MetPy:   461.52311... J/(kg K)  (derived as R / Mw)
    // ~4.3 sig figs agreement.
    assert_metpy("RV", constants::RV, METPY_RV, 4);
}

#[test]
fn cp_d_vs_metpy() {
    // metrust: 1005.7 J/(kg K)  (rounded textbook)
    // MetPy:   1004.6662... J/(kg K)  (derived from Rd and heat capacity ratio)
    // ~3.0 sig figs agreement (rel_err = 1.03e-3).
    assert_metpy("CP_D", constants::CP_D, METPY_CP_D, 2);
}

#[test]
fn cv_d_vs_metpy() {
    // metrust: 718.0 J/(kg K)
    // MetPy:   717.6187... J/(kg K)
    // ~3.3 sig figs agreement.
    assert_metpy("CV_D", constants::CV_D, METPY_CV_D, 3);
}

#[test]
fn cp_v_vs_metpy() {
    // metrust: 1875.0 J/(kg K)
    // MetPy:   1860.078... J/(kg K)  (derived from Rv and wv heat capacity ratio)
    // ~2 sig figs agreement -- largest discrepancy.
    assert_metpy("CP_V", constants::CP_V, METPY_CP_V, 2);
}

#[test]
fn cp_l_vs_metpy() {
    // metrust: 4218.0 J/(kg K)
    // MetPy:   4219.4 J/(kg K)
    // ~3.5 sig figs agreement.
    assert_metpy("CP_L", constants::CP_L, METPY_CP_L, 3);
}

#[test]
fn lv_vs_metpy() {
    // metrust: 2.501e6 J/kg
    // MetPy:   2.500840e6 J/kg
    // ~4.2 sig figs agreement.
    assert_metpy("LV", constants::LV, METPY_LV, 4);
}

#[test]
fn lf_vs_metpy() {
    // metrust: 3.34e5 J/kg
    // MetPy:   3.337e5 J/kg
    // ~3.0 sig figs agreement.
    assert_metpy("LF", constants::LF, METPY_LF, 3);
}

#[test]
fn ls_vs_metpy() {
    // metrust: 2.834e6 J/kg
    // MetPy:   2.83454e6 J/kg
    // ~3.7 sig figs agreement.
    assert_metpy("LS", constants::LS, METPY_LS, 3);
}

#[test]
fn epsilon_vs_metpy() {
    // metrust: derived as MOLECULAR_WEIGHT_WATER / MOLECULAR_WEIGHT_DRY_AIR
    // MetPy:   0.62195691...
    // Agreement depends on molecular weight precision.
    assert_metpy("EPSILON", constants::EPSILON, METPY_EPSILON, 4);
}

#[test]
fn kappa_vs_metpy() {
    // metrust: derived as RD / CP_D = 287.058 / 1005.7
    // MetPy:   0.28571428... (exactly 2/7)
    // MetPy uses Cp_d/Cv_d = 1.4 so kappa = 1/1.4 * (1.4-1)/1.4... = 2/7
    // metrust kappa = 287.058/1005.7 ~ 0.28543..., differs from MetPy's 2/7.
    let metrust_kappa = constants::KAPPA;
    assert_metpy("KAPPA", metrust_kappa, METPY_KAPPA, 3);
}

#[test]
fn dry_air_density_stp_vs_metpy() {
    // metrust DRY_AIR_DENSITY_STP: 1.275 (hardcoded)
    // metrust RHO_D_STP: P_STP / (RD * T_STP) = 101325 / (287.058 * 288.15)
    // MetPy:  1.27539597... (derived from its own Rd and T0)
    //
    // Note: MetPy uses P0=100000 Pa and T0=273.16 K for its STP,
    // while metrust uses P_STP=101325 Pa and T_STP=288.15 K.
    // The metrust RHO_D_STP (computed) will not match MetPy because the
    // reference conditions differ.  The hardcoded DRY_AIR_DENSITY_STP=1.275
    // is a textbook approximation.
    assert_metpy(
        "DRY_AIR_DENSITY_STP (hardcoded)",
        constants::DRY_AIR_DENSITY_STP,
        METPY_DRY_AIR_DENSITY_STP,
        3,
    );
}

// ==========================================================================
// Tests: MetPy alias consistency (short names equal long names in metrust)
// ==========================================================================

#[test]
#[allow(non_snake_case)]
fn metpy_short_aliases_are_consistent() {
    assert_eq!(constants::g, constants::EARTH_GRAVITY);
    assert_eq!(constants::Rd, constants::RD);
    assert_eq!(constants::Rv, constants::RV);
    assert_eq!(constants::Cp_d, constants::CP_D);
    assert_eq!(constants::Cv_d, constants::CV_D);
    assert_eq!(constants::Lv, constants::LV);
    assert_eq!(constants::Lf, constants::LF);
    assert_eq!(constants::Ls, constants::LS);
    assert_eq!(constants::Re, constants::EARTH_AVG_RADIUS);
}

#[test]
fn metpy_long_name_aliases_are_consistent() {
    assert_eq!(constants::WATER_HEAT_VAPORIZATION, constants::LV);
    assert_eq!(constants::WATER_HEAT_FUSION, constants::LF);
    assert_eq!(constants::WATER_HEAT_SUBLIMATION, constants::LS);
    assert_eq!(constants::WATER_SPECIFIC_HEAT_LIQUID, constants::CP_L);
    assert_eq!(constants::WATER_SPECIFIC_HEAT_VAPOR, constants::CP_V);
    assert_eq!(constants::WATER_MOLECULAR_WEIGHT, constants::MOLECULAR_WEIGHT_WATER);
    assert_eq!(constants::WATER_GAS_CONSTANT, constants::RV);
    assert_eq!(constants::DRY_AIR_MOLECULAR_WEIGHT, constants::MOLECULAR_WEIGHT_DRY_AIR);
    assert_eq!(constants::DRY_AIR_SPEC_HEAT_PRESS, constants::CP_D);
    assert_eq!(constants::DRY_AIR_SPEC_HEAT_VOL, constants::CV_D);
    assert_eq!(constants::DRY_AIR_GAS_CONSTANT, constants::RD);
    assert_eq!(constants::NOAA_MEAN_EARTH_RADIUS, constants::EARTH_AVG_RADIUS);
    assert_eq!(
        constants::EARTH_GRAVITATIONAL_ACCELERATION,
        constants::EARTH_GRAVITY
    );
    assert_eq!(constants::POISSON_EXPONENT_DRY_AIR, constants::KAPPA);
}

// ==========================================================================
// Tests: MetPy constants that metrust is MISSING
// ==========================================================================

/// Documents all MetPy constants that metrust does not currently expose.
///
/// MetPy has these constants that metrust lacks:
///   - G               (gravitational constant, 6.6743e-11)
///   - GM              (geocentric gravitational constant, 3.986005e14)
///   - earth_mass / me (5.9722e24 kg)
///   - earth_orbit_eccentricity (0.0167)
///   - earth_sfc_avg_dist_sun / d (1.4960e11 m)
///   - earth_solar_irradiance / S (1360.8 W/m^2)
///   - density_ice / rho_i (917 kg/m^3)
///   - ice_specific_heat / Cp_i (2090 J/(kg K))
///   - Cv_v             (water vapour Cv, 1398.55 J/(kg K))
///   - sat_pressure_0c  (611.2 Pa)
///   - water_triple_point_temperature / T0 (273.16 K)
///   - dry_air_spec_heat_ratio (1.4)
///   - wv_specific_heat_ratio (1.33)
///   - dry_adiabatic_lapse_rate / gamma_d (9.761e-3 K/m)
///   - P0 / pot_temp_ref_press (100000 Pa)
///   - molecular_weight_ratio (same as epsilon)
///   - delta (max declination in radians, 0.4093 rad)
///   - Md (same as dry_air_molecular_weight)
///   - Mw (same as water_molecular_weight)
#[test]
fn document_missing_metpy_constants() {
    // This test always passes.  Its purpose is to document the gap
    // between metrust and MetPy for future implementation work.
    //
    // Constants present in MetPy but absent from metrust::constants:
    let missing: &[(&str, f64, &str)] = &[
        ("G (gravitational constant)", METPY_G_GRAV, "m^3 kg^-1 s^-2"),
        (
            "GM (geocentric gravitational const)",
            3.986005e14,
            "m^3 s^-2",
        ),
        ("earth_mass", METPY_EARTH_MASS, "kg"),
        (
            "earth_orbit_eccentricity",
            METPY_EARTH_ORBIT_ECCENTRICITY,
            "dimensionless",
        ),
        (
            "earth_sfc_avg_dist_sun",
            METPY_EARTH_SFC_AVG_DIST_SUN,
            "m",
        ),
        (
            "earth_solar_irradiance",
            METPY_EARTH_SOLAR_IRRADIANCE,
            "W m^-2",
        ),
        ("density_ice", METPY_DENSITY_ICE, "kg m^-3"),
        ("ice_specific_heat (Cp_i)", METPY_CP_I, "J kg^-1 K^-1"),
        ("Cv_v (water vapour Cv)", METPY_CV_V, "J kg^-1 K^-1"),
        ("sat_pressure_0c", METPY_SAT_PRESSURE_0C, "Pa"),
        (
            "water_triple_point_temperature (T0)",
            METPY_WATER_TRIPLE_POINT,
            "K",
        ),
        (
            "dry_air_spec_heat_ratio",
            METPY_DRY_AIR_SPEC_HEAT_RATIO,
            "dimensionless",
        ),
        (
            "wv_specific_heat_ratio",
            METPY_WV_SPEC_HEAT_RATIO,
            "dimensionless",
        ),
        (
            "dry_adiabatic_lapse_rate (gamma_d)",
            METPY_DRY_ADIABATIC_LAPSE_RATE,
            "K m^-1",
        ),
        ("P0 (pot_temp_ref_press)", METPY_P0, "Pa"),
    ];

    // Print summary for human review (visible with `cargo test -- --nocapture`).
    for (name, value, unit) in missing {
        eprintln!("  MISSING: {name:42} = {value:.10e} {unit}");
    }
    assert!(
        !missing.is_empty(),
        "Update this test when missing constants are added"
    );
}

// ==========================================================================
// Tests: Derived-constant self-consistency
// ==========================================================================

#[test]
fn epsilon_equals_mw_over_md() {
    let computed = constants::MOLECULAR_WEIGHT_WATER / constants::MOLECULAR_WEIGHT_DRY_AIR;
    assert!(
        (constants::EPSILON - computed).abs() < 1e-15,
        "EPSILON should be Mw/Md"
    );
}

#[test]
fn kappa_equals_rd_over_cpd() {
    let computed = constants::RD / constants::CP_D;
    assert!(
        (constants::KAPPA - computed).abs() < 1e-15,
        "KAPPA should be Rd/Cp_d"
    );
}

#[test]
fn rho_d_stp_self_consistent() {
    // RHO_D_STP is computed as P_STP / (RD * T_STP) at compile time.
    let expected = constants::P_STP / (constants::RD * constants::T_STP);
    assert!(
        (constants::RHO_D_STP - expected).abs() < 1e-10,
        "RHO_D_STP should be P_STP / (RD * T_STP)"
    );
}

// ==========================================================================
// Tests: Known-exact constants (no tolerance needed)
// ==========================================================================

#[test]
fn standard_atmosphere_pressure() {
    assert_eq!(constants::P_STP, 101325.0);
}

#[test]
fn standard_temperature() {
    // metrust uses 288.15 K (ICAO standard atmosphere).
    // MetPy does NOT expose a standard-atmosphere temperature.
    assert_eq!(constants::T_STP, 288.15);
}

#[test]
fn freezing_point_of_water() {
    assert_eq!(constants::T_FREEZE, 273.15);
}

#[test]
fn stefan_boltzmann() {
    // MetPy does not expose Stefan-Boltzmann, but metrust does.
    // Verify against CODATA 2018 exact value.
    assert_eq!(constants::STEFAN_BOLTZMANN, 5.670374419e-8);
}

// ==========================================================================
// Summary table test -- runs all comparisons in one place for --nocapture
// ==========================================================================

#[test]
fn print_comparison_summary() {
    let comparisons: &[(&str, f64, f64, u32)] = &[
        ("EARTH_GRAVITY", constants::EARTH_GRAVITY, METPY_EARTH_GRAVITY, 10),
        ("EARTH_AVG_RADIUS", constants::EARTH_AVG_RADIUS, METPY_EARTH_AVG_RADIUS, 4),
        ("OMEGA", constants::OMEGA, METPY_OMEGA, 6),
        ("EARTH_MAX_DECLINATION", constants::EARTH_MAX_DECLINATION, METPY_EARTH_MAX_DECLINATION_DEG, 10),
        ("R (universal gas const)", constants::R, METPY_R, 10),
        ("RD", constants::RD, METPY_RD, 4),
        ("RV", constants::RV, METPY_RV, 4),
        ("CP_D", constants::CP_D, METPY_CP_D, 2),
        ("CV_D", constants::CV_D, METPY_CV_D, 3),
        ("CP_V", constants::CP_V, METPY_CP_V, 2),
        ("CP_L", constants::CP_L, METPY_CP_L, 3),
        ("LV", constants::LV, METPY_LV, 4),
        ("LF", constants::LF, METPY_LF, 3),
        ("LS", constants::LS, METPY_LS, 3),
        ("MOLECULAR_WEIGHT_DRY_AIR", constants::MOLECULAR_WEIGHT_DRY_AIR, METPY_DRY_AIR_MOLECULAR_WEIGHT, 4),
        ("MOLECULAR_WEIGHT_WATER", constants::MOLECULAR_WEIGHT_WATER, METPY_WATER_MOLECULAR_WEIGHT, 4),
        ("EPSILON", constants::EPSILON, METPY_EPSILON, 4),
        ("KAPPA", constants::KAPPA, METPY_KAPPA, 3),
        ("RHO_L", constants::RHO_L, METPY_DENSITY_WATER, 5),
        ("DRY_AIR_DENSITY_STP", constants::DRY_AIR_DENSITY_STP, METPY_DRY_AIR_DENSITY_STP, 3),
    ];

    eprintln!();
    eprintln!("{:<30} {:>18} {:>18} {:>10} {:>5}", "Constant", "metrust", "MetPy", "rel_err", "pass");
    eprintln!("{}", "-".repeat(85));

    for (name, actual, expected, sig_figs) in comparisons {
        let denom = expected.abs().max(actual.abs()).max(1e-30);
        let rel = (actual - expected).abs() / denom;
        let tol = 10.0_f64.powi(-(*sig_figs as i32));
        let ok = if rel < tol { "OK" } else { "FAIL" };
        eprintln!(
            "{:<30} {:>18.10e} {:>18.10e} {:>10.2e} {:>5}",
            name, actual, expected, rel, ok
        );
    }
    eprintln!();
}
