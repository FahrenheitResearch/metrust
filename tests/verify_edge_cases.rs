//! Edge case verification tests for metrust.
//!
//! These tests ensure that metrust handles edge inputs (NaN, zero, negative,
//! infinity, empty arrays, single-element arrays, extreme values) in a manner
//! consistent with MetPy's documented behavior.
//!
//! Key convention differences between metrust and MetPy:
//! - metrust `saturation_vapor_pressure` returns hPa; MetPy returns Pa
//! - metrust `relative_humidity_from_dewpoint` returns percent; MetPy returns fraction
//! - metrust `saturation_mixing_ratio` returns g/kg; MetPy returns kg/kg
//! - metrust `potential_temperature` returns K; MetPy returns K (same)
//! - metrust `pressure_to_height_std` returns m; MetPy returns m (same)
//!
//! All expected values were obtained from MetPy 1.7.1 and converted to metrust units.

use metrust::calc;

// ============================================================================
// Helper
// ============================================================================

/// Assert that two f64 values are approximately equal within a relative tolerance,
/// or both are NaN.
fn assert_approx(actual: f64, expected: f64, tol: f64, msg: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{msg}: expected NaN, got {actual}");
        return;
    }
    if expected.is_infinite() {
        assert!(
            actual.is_infinite() && actual.signum() == expected.signum(),
            "{msg}: expected {expected}, got {actual}"
        );
        return;
    }
    let diff = (actual - expected).abs();
    let denom = expected.abs().max(1e-15);
    assert!(
        diff / denom < tol || diff < 1e-10,
        "{msg}: expected {expected}, got {actual} (diff={diff}, rel={:.2e})",
        diff / denom
    );
}

// ============================================================================
// 1. NaN Handling — Scalar NaN Inputs
// ============================================================================
// MetPy propagates NaN through all scalar calculations: any NaN input
// produces NaN output (no errors, no panics).

#[test]
fn nan_potential_temperature_nan_pressure() {
    // MetPy: pot_temp(NaN hPa, 25C) = NaN K
    let result = calc::potential_temperature(f64::NAN, 25.0);
    assert!(result.is_nan(), "pot_temp(NaN, 25C) should be NaN, got {result}");
}

#[test]
fn nan_potential_temperature_nan_temperature() {
    // MetPy: pot_temp(1000hPa, NaN C) = NaN K
    let result = calc::potential_temperature(1000.0, f64::NAN);
    assert!(result.is_nan(), "pot_temp(1000, NaN) should be NaN, got {result}");
}

#[test]
fn nan_potential_temperature_both_nan() {
    // MetPy: pot_temp(NaN, NaN) = NaN K
    let result = calc::potential_temperature(f64::NAN, f64::NAN);
    assert!(result.is_nan(), "pot_temp(NaN, NaN) should be NaN, got {result}");
}

#[test]
fn nan_saturation_vapor_pressure() {
    // MetPy: sat_vp(NaN C) = NaN
    let result = calc::saturation_vapor_pressure(f64::NAN);
    assert!(result.is_nan(), "sat_vp(NaN) should be NaN, got {result}");
}

#[test]
fn nan_wind_speed_nan_u() {
    // MetPy: wind_speed(NaN, 5) = NaN
    let result = calc::wind_speed(&[f64::NAN], &[5.0]);
    assert!(result[0].is_nan(), "wind_speed(NaN, 5) should be NaN, got {}", result[0]);
}

#[test]
fn nan_wind_speed_nan_v() {
    // MetPy: wind_speed(5, NaN) = NaN
    let result = calc::wind_speed(&[5.0], &[f64::NAN]);
    assert!(result[0].is_nan(), "wind_speed(5, NaN) should be NaN, got {}", result[0]);
}

#[test]
fn nan_wind_direction_nan_u() {
    // MetPy: wind_direction(NaN, 5) = NaN
    let result = calc::wind_direction(&[f64::NAN], &[5.0]);
    assert!(result[0].is_nan(), "wind_direction(NaN, 5) should be NaN, got {}", result[0]);
}

#[test]
fn nan_relative_humidity_from_dewpoint_nan_t() {
    // MetPy: rh_from_dp(NaN, 15C) = NaN
    // metrust rh_from_dewpoint returns percent
    let result = calc::relative_humidity_from_dewpoint(f64::NAN, 15.0);
    assert!(result.is_nan(), "rh(NaN, 15C) should be NaN, got {result}");
}

#[test]
fn nan_relative_humidity_from_dewpoint_nan_td() {
    // MetPy: rh_from_dp(25C, NaN) = NaN
    let result = calc::relative_humidity_from_dewpoint(25.0, f64::NAN);
    assert!(result.is_nan(), "rh(25C, NaN) should be NaN, got {result}");
}

// ============================================================================
// 2. NaN Handling — Arrays with NaN Elements
// ============================================================================
// MetPy propagates NaN element-wise: non-NaN elements compute normally.

#[test]
fn nan_wind_speed_array() {
    // MetPy: wind_speed([3, NaN, 0, 5], [4, 5, NaN, 12])
    //   = [5.0, NaN, NaN, 13.0]
    let u = vec![3.0, f64::NAN, 0.0, 5.0];
    let v = vec![4.0, 5.0, f64::NAN, 12.0];
    let result = calc::wind_speed(&u, &v);
    assert_approx(result[0], 5.0, 1e-10, "ws[0]");
    assert!(result[1].is_nan(), "ws[1] should be NaN");
    assert!(result[2].is_nan(), "ws[2] should be NaN");
    assert_approx(result[3], 13.0, 1e-10, "ws[3]");
}

#[test]
fn nan_wind_direction_array() {
    // MetPy: wind_direction([3, NaN, 0, 5], [4, 5, NaN, 12])
    //   = [216.87, NaN, NaN, 202.62]
    let u = vec![3.0, f64::NAN, 0.0, 5.0];
    let v = vec![4.0, 5.0, f64::NAN, 12.0];
    let result = calc::wind_direction(&u, &v);
    assert_approx(result[0], 216.8699, 1e-3, "wd[0]");
    assert!(result[1].is_nan(), "wd[1] should be NaN");
    assert!(result[2].is_nan(), "wd[2] should be NaN");
    assert_approx(result[3], 202.6199, 1e-3, "wd[3]");
}

// ============================================================================
// 3. Boundary Conditions — Zero Values
// ============================================================================

#[test]
fn zero_wind_speed() {
    // MetPy: wind_speed(0, 0) = 0.0
    let result = calc::wind_speed(&[0.0], &[0.0]);
    assert_approx(result[0], 0.0, 1e-15, "wind_speed(0,0)");
}

#[test]
fn zero_wind_direction() {
    // MetPy: wind_direction(0, 0) = 0.0 deg
    // metrust returns 0.0 for calm wind
    let result = calc::wind_direction(&[0.0], &[0.0]);
    assert_approx(result[0], 0.0, 1e-10, "wind_direction(0,0)");
}

#[test]
fn zero_wind_components() {
    // MetPy: wind_components(0, 270) = u=0, v=0
    let (u, v) = calc::wind_components(&[0.0], &[270.0]);
    assert!(u[0].abs() < 1e-10, "u should be ~0, got {}", u[0]);
    assert!(v[0].abs() < 1e-10, "v should be ~0, got {}", v[0]);
}

#[test]
fn zero_saturation_vapor_pressure() {
    // MetPy: sat_vp(0C) = 610.756 Pa = 6.1078 hPa (metrust uses hPa)
    let result = calc::saturation_vapor_pressure(0.0);
    // metrust uses Bolton formula: 6.112 * exp(17.67*0/(0+243.5)) = 6.112 hPa
    assert!(result > 5.0 && result < 7.0, "sat_vp(0C) should be ~6.1 hPa, got {result}");
}

#[test]
fn zero_pressure_to_height() {
    // MetPy: pressure_to_height(0 hPa) = 44307.692 m (returns finite, not NaN or inf)
    // Formula: (T0/L) * (1 - (0/P0)^(1/exp)) => depends on 0^x behavior
    let result = calc::pressure_to_height_std(0.0);
    // The standard atmosphere formula with p=0 involves 0^(small positive) = 0,
    // so result = (T0/L) * (1 - 0) = T0/L = 288.15/0.0065 = 44330.77 m
    assert!(result.is_finite(), "p_to_h(0) should be finite, got {result}");
    assert!((result - 44330.77).abs() < 100.0, "p_to_h(0) ~ 44331 m, got {result}");
}

// ============================================================================
// 4. Boundary Conditions — Negative and Extreme Temperature Values
// ============================================================================

#[test]
fn very_cold_saturation_vapor_pressure() {
    // MetPy: sat_vp(-100C) = 3.467e-3 Pa = 3.467e-5 hPa
    // metrust uses Bolton formula which gives a very small but positive number
    let result = calc::saturation_vapor_pressure(-100.0);
    assert!(result > 0.0 && result < 1.0, "sat_vp(-100C) should be tiny but positive, got {result}");
}

#[test]
fn very_low_pressure_potential_temperature() {
    // MetPy: pot_temp(1 hPa, -50C) = 1605.979 K
    // metrust: (223.15) * (1000/1)^0.28571
    let result = calc::potential_temperature(1.0, -50.0);
    assert!(result > 1000.0, "pot_temp(1 hPa, -50C) should be large, got {result}");
}

#[test]
fn very_high_pressure_potential_temperature() {
    // MetPy: pot_temp(2000 hPa, 50C) = 265.091 K
    // High pressure means theta < T
    let result = calc::potential_temperature(2000.0, 50.0);
    assert!(result < 323.15, "pot_temp(2000 hPa, 50C) should be less than T in K, got {result}");
    assert!(result > 200.0, "pot_temp(2000 hPa, 50C) should be reasonable, got {result}");
}

// ============================================================================
// 5. Boundary Conditions — Humidity Edge Cases
// ============================================================================

#[test]
fn saturated_rh_t_equals_td() {
    // MetPy: rh(25C, 25C) = 1.0 (fraction) = 100% (metrust returns percent)
    let result = calc::relative_humidity_from_dewpoint(25.0, 25.0);
    assert_approx(result, 100.0, 1e-6, "RH when T=Td should be 100%");
}

#[test]
fn very_dry_rh() {
    // MetPy: rh(25C, -40C) = 0.006003 (fraction) = 0.6003% (metrust returns percent)
    let result = calc::relative_humidity_from_dewpoint(25.0, -40.0);
    assert!(result > 0.0 && result < 2.0, "very dry RH should be small but positive, got {result}");
}

#[test]
fn supersaturated_rh_td_above_t() {
    // MetPy: rh(20C, 30C) = 1.8138 (fraction) = 181.38% (supersaturated, no error)
    // MetPy does NOT clamp or error — it returns > 100%
    let result = calc::relative_humidity_from_dewpoint(20.0, 30.0);
    assert!(result > 100.0, "RH when Td>T should be > 100%, got {result}");
}

// ============================================================================
// 6. Empty and Single-Element Arrays
// ============================================================================

#[test]
fn empty_array_wind_speed() {
    // MetPy: wind_speed([], []) = [] (empty, no error)
    let result = calc::wind_speed(&[], &[]);
    assert!(result.is_empty(), "wind_speed([], []) should return empty vec");
}

#[test]
fn empty_array_wind_direction() {
    // MetPy: wind_direction([], []) = [] (empty, no error)
    let result = calc::wind_direction(&[], &[]);
    assert!(result.is_empty(), "wind_direction([], []) should return empty vec");
}

#[test]
fn empty_array_wind_components() {
    // MetPy: wind_components([], []) = ([], [])
    let (u, v) = calc::wind_components(&[], &[]);
    assert!(u.is_empty() && v.is_empty(), "wind_components([], []) should return empty vecs");
}

#[test]
fn single_element_wind_speed() {
    // MetPy: wind_speed([5], [3]) = [5.831]
    let result = calc::wind_speed(&[5.0], &[3.0]);
    assert_eq!(result.len(), 1);
    assert_approx(result[0], 5.8309518948, 1e-8, "wind_speed([5],[3])");
}

#[test]
fn single_element_wind_direction() {
    // MetPy: wind_direction([5], [3]) = [239.036]
    let result = calc::wind_direction(&[5.0], &[3.0]);
    assert_eq!(result.len(), 1);
    assert_approx(result[0], 239.036243, 1e-4, "wind_direction([5],[3])");
}

#[test]
fn single_element_wind_components() {
    let (u, v) = calc::wind_components(&[10.0], &[180.0]);
    assert_eq!(u.len(), 1);
    assert_eq!(v.len(), 1);
    // wind from south: u ~ 0, v ~ +10
    assert!(u[0].abs() < 1e-10, "u should be ~0 for 180 deg");
    assert_approx(v[0], 10.0, 1e-10, "v should be +10 for 180 deg");
}

// ============================================================================
// 7. Infinity Handling
// ============================================================================

#[test]
fn infinity_potential_temperature() {
    // MetPy: pot_temp(inf hPa, 25C) = 0.0 K (zero, not NaN)
    // (1000/inf)^0.286 = 0, so T_K * 0 = 0
    let result = calc::potential_temperature(f64::INFINITY, 25.0);
    assert_approx(result, 0.0, 1e-15, "pot_temp(inf, 25C) should be 0");
}

#[test]
fn infinity_wind_speed() {
    // MetPy: wind_speed(inf, 5) = inf
    let result = calc::wind_speed(&[f64::INFINITY], &[5.0]);
    assert!(result[0].is_infinite() && result[0] > 0.0,
        "wind_speed(inf, 5) should be +inf, got {}", result[0]);
}

#[test]
fn neg_infinity_saturation_vapor_pressure() {
    // MetPy: sat_vp(-inf C) = NaN (exp(-inf) in Bolton formula -> 0, then 6.112*exp(-inf) -> 0)
    // Actually MetPy uses a different formula and returns NaN. For Bolton:
    // 6.112 * exp(17.67 * (-inf) / (-inf + 243.5)) = 6.112 * exp(-inf) = 0
    // Behavior depends on implementation; should be 0 or NaN
    let result = calc::saturation_vapor_pressure(f64::NEG_INFINITY);
    // Accept either 0.0 or NaN — both are valid for this unphysical input
    assert!(result == 0.0 || result.is_nan(),
        "sat_vp(-inf) should be 0.0 or NaN, got {result}");
}

// ============================================================================
// 8. Extreme Values
// ============================================================================

#[test]
fn extreme_high_pressure_potential_temperature() {
    // MetPy: pot_temp(1100 hPa, 45C) = 309.603 K
    let result = calc::potential_temperature(1100.0, 45.0);
    assert!(result > 300.0 && result < 320.0,
        "pot_temp(1100, 45C) should be ~309.6 K, got {result}");
}

#[test]
fn extreme_low_pressure_potential_temperature() {
    // MetPy: pot_temp(10 hPa, -60C) = 794.537 K
    let result = calc::potential_temperature(10.0, -60.0);
    assert!(result > 700.0 && result < 900.0,
        "pot_temp(10, -60C) should be ~794.5 K, got {result}");
}

#[test]
fn extreme_strong_winds() {
    // MetPy: wind_speed(100, 100) = 141.421356 m/s
    let result = calc::wind_speed(&[100.0], &[100.0]);
    assert_approx(result[0], 141.42135624, 1e-8, "wind_speed(100, 100)");
}

#[test]
fn extreme_tiny_winds() {
    // MetPy: wind_speed(1e-10, 1e-10) = 1.414e-10
    let result = calc::wind_speed(&[1e-10], &[1e-10]);
    assert_approx(result[0], 1.41421356e-10, 1e-6, "wind_speed(1e-10, 1e-10)");
}

#[test]
fn negative_wind_components_speed() {
    // MetPy: wind_speed(-10, -10) = 14.142 (speed is always positive)
    let result = calc::wind_speed(&[-10.0], &[-10.0]);
    assert_approx(result[0], 14.14213562, 1e-8, "wind_speed(-10, -10)");
}

#[test]
fn negative_wind_components_direction() {
    // MetPy: wind_direction(-10, -10) = 45.0 deg (NE wind)
    let result = calc::wind_direction(&[-10.0], &[-10.0]);
    assert_approx(result[0], 45.0, 1e-6, "wind_direction(-10, -10)");
}

#[test]
fn extreme_hot_saturation_vapor_pressure() {
    // MetPy: sat_vp(60C) = 19792.3 Pa = 197.92 hPa
    // metrust uses Bolton: 6.112 * exp(17.67*60/(60+243.5))
    let result = calc::saturation_vapor_pressure(60.0);
    assert!(result > 100.0, "sat_vp(60C) should be > 100 hPa, got {result}");
}

#[test]
fn extreme_cold_saturation_vapor_pressure() {
    // MetPy: sat_vp(-80C) = 0.1168 Pa = 0.001168 hPa
    // Very small but positive
    let result = calc::saturation_vapor_pressure(-80.0);
    assert!(result > 0.0 && result < 1.0,
        "sat_vp(-80C) should be tiny but positive, got {result}");
}

// ============================================================================
// 9. Wind Direction Edge Cases — Cardinal Directions
// ============================================================================

#[test]
fn wind_direction_north() {
    // MetPy: wind_direction(0, -10) = 360.0 deg (from north)
    let result = calc::wind_direction(&[0.0], &[-10.0]);
    // metrust might return 0.0 or 360.0 — both are valid for "from north"
    assert!(
        (result[0] - 360.0).abs() < 1e-6 || result[0].abs() < 1e-6,
        "wind from north should be 0 or 360 deg, got {}", result[0]
    );
}

#[test]
fn wind_direction_south() {
    // MetPy: wind_direction(0, 10) = 180.0 deg (from south)
    let result = calc::wind_direction(&[0.0], &[10.0]);
    assert_approx(result[0], 180.0, 1e-6, "wind from south");
}

#[test]
fn wind_direction_east() {
    // MetPy: wind_direction(-10, 0) = 90.0 deg (from east)
    let result = calc::wind_direction(&[-10.0], &[0.0]);
    assert_approx(result[0], 90.0, 1e-6, "wind from east");
}

#[test]
fn wind_direction_west() {
    // MetPy: wind_direction(10, 0) = 270.0 deg (from west)
    let result = calc::wind_direction(&[10.0], &[0.0]);
    assert_approx(result[0], 270.0, 1e-6, "wind from west");
}

#[test]
fn wind_direction_northeast() {
    // MetPy: wind_direction(5, -5) = 315.0 deg (from NW... wait, 315 = NW)
    // u>0 means wind is blowing TO east, i.e. FROM west component
    // v<0 means wind is blowing TO south, i.e. FROM north component
    // So wind is FROM northwest = 315 degrees
    let result = calc::wind_direction(&[5.0], &[-5.0]);
    assert_approx(result[0], 315.0, 1e-6, "wind from NW");
}

#[test]
fn wind_direction_southeast() {
    // MetPy: wind_direction(-5, 5) = 135.0 deg (from SE)
    let result = calc::wind_direction(&[-5.0], &[5.0]);
    assert_approx(result[0], 135.0, 1e-6, "wind from SE");
}

// ============================================================================
// 10. Wind Components Edge Cases
// ============================================================================

#[test]
fn wind_components_from_north() {
    // MetPy: wind_components(10, 0) = u ~ 0, v = -10
    let (u, v) = calc::wind_components(&[10.0], &[0.0]);
    assert!(u[0].abs() < 1e-10, "u from north should be ~0, got {}", u[0]);
    assert_approx(v[0], -10.0, 1e-10, "v from north");
}

#[test]
fn wind_components_from_east() {
    // MetPy: wind_components(10, 90) = u = -10, v ~ 0
    let (u, v) = calc::wind_components(&[10.0], &[90.0]);
    assert_approx(u[0], -10.0, 1e-10, "u from east");
    assert!(v[0].abs() < 1e-10, "v from east should be ~0, got {}", v[0]);
}

#[test]
fn wind_components_from_south() {
    // MetPy: wind_components(10, 180) = u ~ 0, v = +10
    let (u, v) = calc::wind_components(&[10.0], &[180.0]);
    assert!(u[0].abs() < 1e-10, "u from south should be ~0, got {}", u[0]);
    assert_approx(v[0], 10.0, 1e-10, "v from south");
}

#[test]
fn wind_components_from_west() {
    // MetPy: wind_components(10, 270) = u = +10, v ~ 0
    let (u, v) = calc::wind_components(&[10.0], &[270.0]);
    assert_approx(u[0], 10.0, 1e-10, "u from west");
    assert!(v[0].abs() < 1e-10, "v from west should be ~0, got {}", v[0]);
}

#[test]
fn wind_components_45_degrees() {
    // MetPy: wind_components(10, 45) = u = -7.071, v = -7.071
    let (u, v) = calc::wind_components(&[10.0], &[45.0]);
    assert_approx(u[0], -7.0710678119, 1e-8, "u from NE");
    assert_approx(v[0], -7.0710678119, 1e-8, "v from NE");
}

#[test]
fn wind_components_360_same_as_0() {
    // MetPy: wind_components(10, 360) = wind_components(10, 0) = u~0, v=-10
    let (u0, v0) = calc::wind_components(&[10.0], &[0.0]);
    let (u360, v360) = calc::wind_components(&[10.0], &[360.0]);
    assert!((u0[0] - u360[0]).abs() < 1e-8,
        "wind_comp(10, 0) u={} != wind_comp(10, 360) u={}", u0[0], u360[0]);
    assert!((v0[0] - v360[0]).abs() < 1e-8,
        "wind_comp(10, 0) v={} != wind_comp(10, 360) v={}", v0[0], v360[0]);
}

// ============================================================================
// 11. Pressure-Height Conversion Edge Cases
// ============================================================================

#[test]
fn pressure_to_height_sea_level() {
    // MetPy: p_to_h(1013.25) = ~0 m
    let result = calc::pressure_to_height_std(1013.25);
    assert!(result.abs() < 0.01, "p_to_h(1013.25) should be ~0 m, got {result}");
}

#[test]
fn pressure_to_height_500hpa() {
    // MetPy: p_to_h(500) = 5571.434 m
    let result = calc::pressure_to_height_std(500.0);
    assert!((result - 5571.4).abs() < 50.0, "p_to_h(500) ~ 5571 m, got {result}");
}

#[test]
fn pressure_to_height_very_low() {
    // MetPy: p_to_h(1 hPa) = 32433 m
    let result = calc::pressure_to_height_std(1.0);
    assert!(result > 30000.0 && result < 35000.0,
        "p_to_h(1) ~ 32433 m, got {result}");
}

#[test]
fn pressure_to_height_above_sea_level_pressure() {
    // MetPy: p_to_h(2000 hPa) = -6119.56 m (negative = below sea level)
    let result = calc::pressure_to_height_std(2000.0);
    assert!(result < 0.0, "p_to_h(2000) should be negative, got {result}");
}

#[test]
fn height_to_pressure_roundtrip() {
    // Round-trip: height -> pressure -> height should be identity
    for h in [0.0, 1000.0, 3000.0, 5000.0, 8000.0, 10000.0] {
        let p = calc::height_to_pressure_std(h);
        let h2 = calc::pressure_to_height_std(p);
        assert!((h - h2).abs() < 0.01,
            "roundtrip failed at h={h}: p={p}, h2={h2}");
    }
}

// ============================================================================
// 12. Heat Index Edge Cases
// ============================================================================

#[test]
fn heat_index_hot_humid() {
    // MetPy: heat_index(35C, 80%) = 56.547 C (with mask_undefined=False)
    let result = calc::heat_index(35.0, 80.0);
    assert!(result > 50.0, "heat_index(35, 80) should be > 50C, got {result}");
}

#[test]
fn heat_index_hot_dry() {
    // MetPy: heat_index(40C, 10%) = 36.705 C
    // Dry heat: heat index close to air temp
    let result = calc::heat_index(40.0, 10.0);
    assert!(result > 34.0 && result < 42.0,
        "heat_index(40, 10) should be near 36-37C, got {result}");
}

#[test]
fn heat_index_below_threshold() {
    // MetPy: heat_index(25C, 50%) returns the Steadman formula result
    // Below 80F (26.67C), MetPy applies simpler formula
    let result = calc::heat_index(25.0, 50.0);
    // Should be close to air temperature
    assert!((result - 25.0).abs() < 5.0,
        "heat_index(25, 50) should be near 25C, got {result}");
}

#[test]
fn heat_index_nws_reference() {
    // MetPy: heat_index(32.2C, 65%) ~ 39.19 C (NWS chart reference)
    let result = calc::heat_index(32.2, 65.0);
    assert!((result - 39.2).abs() < 2.0,
        "heat_index(32.2, 65) ~ 39.2C, got {result}");
}

#[test]
fn heat_index_nan_temperature() {
    // NaN temperature should propagate
    let result = calc::heat_index(f64::NAN, 50.0);
    assert!(result.is_nan(), "heat_index(NaN, 50) should be NaN, got {result}");
}

#[test]
fn heat_index_nan_rh() {
    // NaN humidity should propagate
    let result = calc::heat_index(35.0, f64::NAN);
    assert!(result.is_nan(), "heat_index(35, NaN) should be NaN, got {result}");
}

// ============================================================================
// 13. Windchill Edge Cases
// ============================================================================

#[test]
fn windchill_cold_windy() {
    // MetPy: windchill(-10C, 10m/s) = -20.303 C
    let result = calc::windchill(-10.0, 10.0);
    assert!((result - (-20.3)).abs() < 1.0,
        "windchill(-10, 10) ~ -20.3C, got {result}");
}

#[test]
fn windchill_very_cold() {
    // MetPy: windchill(-50C, 30m/s) = -83.938 C
    let result = calc::windchill(-50.0, 30.0);
    assert!(result < -70.0, "windchill(-50, 30) should be very cold, got {result}");
}

#[test]
fn windchill_warm_passthrough() {
    // MetPy: windchill(15C, 10m/s) = 15C (warm temp, returns temp unchanged)
    // metrust follows same convention: returns temp when T > 50F
    let result = calc::windchill(15.0, 10.0);
    assert_approx(result, 15.0, 1e-6, "windchill(15, 10) should return air temp");
}

#[test]
fn windchill_calm_passthrough() {
    // MetPy: windchill(-10C, 1m/s) = -10C (wind below threshold, returns temp)
    // 1 m/s = 2.24 mph, below 3 mph threshold
    let result = calc::windchill(-10.0, 1.0);
    assert_approx(result, -10.0, 1e-6, "windchill(-10, 1) should return air temp");
}

#[test]
fn windchill_nan_temperature() {
    let result = calc::windchill(f64::NAN, 10.0);
    assert!(result.is_nan(), "windchill(NaN, 10) should be NaN, got {result}");
}

#[test]
fn windchill_nan_wind() {
    let result = calc::windchill(-10.0, f64::NAN);
    assert!(result.is_nan(), "windchill(-10, NaN) should be NaN, got {result}");
}

// ============================================================================
// 14. Apparent Temperature Edge Cases
// ============================================================================

#[test]
fn apparent_temperature_hot_uses_heat_index() {
    // Above 80F (26.67C), uses heat index
    let at = calc::apparent_temperature(35.0, 70.0, 2.0);
    let hi = calc::heat_index(35.0, 70.0);
    assert_approx(at, hi, 1e-10, "apparent_temp hot should equal heat_index");
}

#[test]
fn apparent_temperature_cold_uses_windchill() {
    // Below 50F (10C) and windy, uses windchill
    let at = calc::apparent_temperature(-10.0, 50.0, 10.0);
    let wc = calc::windchill(-10.0, 10.0);
    assert_approx(at, wc, 1e-10, "apparent_temp cold should equal windchill");
}

#[test]
fn apparent_temperature_mild_returns_temp() {
    // Between 50F and 80F, returns air temperature
    let at = calc::apparent_temperature(18.0, 50.0, 3.0);
    assert_approx(at, 18.0, 1e-10, "apparent_temp mild should return air temp");
}

// ============================================================================
// 15. K-Index and Total Totals Edge Cases
// ============================================================================

#[test]
fn k_index_normal() {
    // KI = (T850 - T500) + Td850 - (T700 - Td700)
    // = (20 - (-10)) + 14 - (10 - 2) = 30 + 14 - 8 = 36
    let result = calc::k_index(20.0, 14.0, 10.0, 2.0, -10.0);
    assert_approx(result, 36.0, 1e-10, "k_index");
}

#[test]
fn k_index_nan() {
    let result = calc::k_index(f64::NAN, 14.0, 10.0, 2.0, -10.0);
    assert!(result.is_nan(), "k_index with NaN should be NaN");
}

#[test]
fn total_totals_normal() {
    // TT = (T850 - T500) + (Td850 - T500) = (20-(-10)) + (14-(-10)) = 30+24 = 54
    let result = calc::total_totals(20.0, 14.0, -10.0);
    assert_approx(result, 54.0, 1e-10, "total_totals");
}

#[test]
fn total_totals_nan() {
    let result = calc::total_totals(f64::NAN, 14.0, -10.0);
    assert!(result.is_nan(), "total_totals with NaN should be NaN");
}

// ============================================================================
// 16. Sigma-to-Pressure Edge Cases
// ============================================================================

#[test]
fn sigma_to_pressure_surface() {
    let result = calc::sigma_to_pressure(1.0, 1000.0, 100.0);
    assert_approx(result, 1000.0, 1e-10, "sigma=1 => surface pressure");
}

#[test]
fn sigma_to_pressure_top() {
    let result = calc::sigma_to_pressure(0.0, 1000.0, 100.0);
    assert_approx(result, 100.0, 1e-10, "sigma=0 => model top pressure");
}

#[test]
fn sigma_to_pressure_mid() {
    let result = calc::sigma_to_pressure(0.5, 1000.0, 100.0);
    assert_approx(result, 550.0, 1e-10, "sigma=0.5 => midlevel");
}

#[test]
fn sigma_to_pressure_nan() {
    let result = calc::sigma_to_pressure(f64::NAN, 1000.0, 100.0);
    assert!(result.is_nan(), "sigma_to_pressure(NaN) should be NaN");
}

// ============================================================================
// 17. Mismatched Array Lengths (should panic)
// ============================================================================

#[test]
#[should_panic]
fn mismatched_wind_speed_panics() {
    // MetPy raises ValueError for mismatched shapes
    // metrust should panic (assert_eq! on lengths)
    let _ = calc::wind_speed(&[1.0, 2.0, 3.0], &[1.0, 2.0]);
}

#[test]
#[should_panic]
fn mismatched_wind_direction_panics() {
    let _ = calc::wind_direction(&[1.0, 2.0, 3.0], &[1.0, 2.0]);
}

#[test]
#[should_panic]
fn mismatched_wind_components_panics() {
    let _ = calc::wind_components(&[10.0, 20.0], &[180.0]);
}

// ============================================================================
// 18. Large Array Consistency
// ============================================================================

#[test]
fn large_array_wind_speed_all_finite() {
    // Generate a large array and verify all results are finite (no NaN/inf)
    let n = 10000;
    let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin() * 10.0).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3).cos() * 10.0).collect();
    let result = calc::wind_speed(&u, &v);
    assert_eq!(result.len(), n);
    for (i, val) in result.iter().enumerate() {
        assert!(val.is_finite() && *val >= 0.0,
            "wind_speed[{i}] = {val} (should be finite and non-negative)");
    }
}

#[test]
fn large_array_with_nan_propagates() {
    // NaN at specific positions should propagate, others should be finite
    let n = 1000;
    let mut u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin() * 10.0).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3).cos() * 10.0).collect();
    // Set every 100th element to NaN
    for i in (0..n).step_by(100) {
        u[i] = f64::NAN;
    }
    let result = calc::wind_speed(&u, &v);
    assert_eq!(result.len(), n);
    let nan_count = result.iter().filter(|v| v.is_nan()).count();
    // At least the NaN positions should be NaN
    assert!(nan_count >= n / 100,
        "expected at least {} NaN values, got {}", n / 100, nan_count);
}

// ============================================================================
// 19. Wind Speed/Direction/Components Round-Trip
// ============================================================================

#[test]
fn wind_roundtrip_speed_direction_components() {
    // speed, dir -> u, v -> speed, dir  should round-trip
    let speeds = vec![5.0, 10.0, 20.0, 0.5];
    let dirs = vec![45.0, 180.0, 270.0, 315.0];
    let (u, v) = calc::wind_components(&speeds, &dirs);
    let speeds_back = calc::wind_speed(&u, &v);
    let dirs_back = calc::wind_direction(&u, &v);

    for i in 0..speeds.len() {
        assert_approx(speeds_back[i], speeds[i], 1e-8,
            &format!("speed roundtrip [{i}]"));
        // Direction may differ by 360 for the 0/360 boundary
        let dir_diff = (dirs_back[i] - dirs[i] + 360.0) % 360.0;
        assert!(dir_diff < 1e-6 || (360.0 - dir_diff) < 1e-6,
            "direction roundtrip [{i}]: expected {}, got {}", dirs[i], dirs_back[i]);
    }
}

// ============================================================================
// 20. Potential Temperature Exact Reference Values
// ============================================================================

#[test]
fn potential_temperature_reference_values() {
    // MetPy reference values (returns K)
    // metrust: potential_temperature(p_hpa, t_celsius) -> K
    let cases = [
        (1000.0, 25.0, 298.15),
        (1013.25, 15.0, 287.0683),
    ];
    for (p, t, expected) in cases {
        let result = calc::potential_temperature(p, t);
        assert!((result - expected).abs() < 0.5,
            "pot_temp({p}, {t}C) = {result}, expected ~{expected}");
    }
}

// ============================================================================
// 21. Relative Humidity Reference Values
// ============================================================================

#[test]
fn relative_humidity_reference_values() {
    // MetPy returns fraction; metrust returns percent
    // MetPy rh(25, 25) = 1.0 => metrust = 100.0
    let rh = calc::relative_humidity_from_dewpoint(25.0, 25.0);
    assert_approx(rh, 100.0, 1e-4, "rh(25, 25) = 100%");

    // MetPy rh(25, 15) = 0.5386 => metrust = 53.86
    let rh = calc::relative_humidity_from_dewpoint(25.0, 15.0);
    assert!((rh - 53.86).abs() < 1.0, "rh(25, 15) ~ 53.86%, got {rh}");
}

// ============================================================================
// 22. Altimeter/Station Pressure Edge Cases
// ============================================================================

#[test]
fn altimeter_station_at_sea_level() {
    // At sea level, altimeter = station pressure
    let station = calc::altimeter_to_station_pressure(1013.25, 0.0);
    assert_approx(station, 1013.25, 1e-6, "station at sea level");
}

#[test]
fn altimeter_station_roundtrip() {
    let elev = 1609.0; // Denver
    let altimeter = 1013.25;
    let station = calc::altimeter_to_station_pressure(altimeter, elev);
    let alt_back = calc::station_to_altimeter_pressure(station, elev);
    assert!((alt_back - altimeter).abs() < 0.01,
        "roundtrip: {altimeter} -> {station} -> {alt_back}");
}

#[test]
fn altimeter_station_nan() {
    let result = calc::altimeter_to_station_pressure(f64::NAN, 100.0);
    assert!(result.is_nan(), "altimeter_to_station(NaN, 100) should be NaN");
}

// ============================================================================
// 23. Mixing Ratio Edge Cases
// ============================================================================

#[test]
fn mixing_ratio_normal() {
    // mixing_ratio(1013.25, 20C) should be reasonable
    let result = calc::mixing_ratio(1013.25, 20.0);
    assert!(result > 10.0 && result < 20.0,
        "mixing_ratio(1013.25, 20C) ~ 14 g/kg, got {result}");
}

#[test]
fn mixing_ratio_nan() {
    let result = calc::mixing_ratio(f64::NAN, 20.0);
    assert!(result.is_nan(), "mixing_ratio(NaN, 20) should be NaN");
}

#[test]
fn mixing_ratio_very_cold() {
    // Very cold temperatures should give very small mixing ratios
    let result = calc::mixing_ratio(1013.25, -40.0);
    assert!(result > 0.0 && result < 1.0,
        "mixing_ratio at -40C should be tiny, got {result}");
}

// ============================================================================
// 24. LCL Edge Cases
// ============================================================================

#[test]
fn lcl_saturated() {
    // When T = Td, LCL should be at the surface (p_lcl ~ p_sfc)
    let (p_lcl, t_lcl) = calc::lcl(1000.0, 25.0, 25.0);
    assert!((p_lcl - 1000.0).abs() < 5.0,
        "LCL pressure when saturated should be ~1000 hPa, got {p_lcl}");
    assert!((t_lcl - 25.0).abs() < 2.0,
        "LCL temperature when saturated should be ~25C, got {t_lcl}");
}

#[test]
fn lcl_very_dry() {
    // Very dry air: LCL should be at a much lower pressure (higher altitude)
    let (p_lcl, _) = calc::lcl(1000.0, 30.0, -10.0);
    assert!(p_lcl < 700.0,
        "LCL for very dry air should be low pressure, got {p_lcl}");
}

#[test]
fn lcl_nan() {
    let (p_lcl, t_lcl) = calc::lcl(f64::NAN, 25.0, 15.0);
    assert!(p_lcl.is_nan() || t_lcl.is_nan(),
        "LCL with NaN input should produce NaN");
}
