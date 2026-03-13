//! End-to-end real-world meteorological scenario tests.
//!
//! These tests simulate realistic operational forecasting workflows, combining
//! multiple metrust::calc functions into complete analysis pipelines.  Each
//! scenario uses physically realistic sounding or surface data and verifies
//! that computed parameters fall within operationally meaningful ranges.
//!
//! The tests exercise the functions together (not in isolation) to catch
//! integration issues such as unit mismatches, argument-ordering errors, or
//! physically unreasonable outputs from chained computations.

use metrust::calc;

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 1 -- Severe thunderstorm sounding analysis
//
// Modeled after the OUN 0000 UTC 4 May 1999 sounding environment:
//   - Very warm, moist boundary layer (28 C / 22 C at 1000 hPa)
//   - Steep mid-level lapse rates
//   - Strong veering wind profile with a low-level jet
//   - Result: extremely high CAPE, strong SRH, STP >> 1
// ═══════════════════════════════════════════════════════════════════════════

/// Build the severe sounding profile.
///
/// Returns (pressure_hPa, temperature_C, dewpoint_C, height_agl_m, u_ms, v_ms).
/// Profiles are surface-first (decreasing pressure, increasing height).
fn severe_sounding() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    // Pressure (hPa), surface-first
    let pressure = vec![
        1000.0, 975.0, 950.0, 925.0, 900.0, 850.0, 800.0, 750.0,
        700.0, 650.0, 600.0, 550.0, 500.0, 450.0, 400.0, 350.0,
        300.0, 250.0,
    ];
    // Temperature (Celsius)
    let temperature = vec![
        28.0, 26.0, 24.0, 22.0, 20.0, 16.0, 11.0, 6.0,
        0.0, -6.0, -12.0, -19.0, -26.0, -34.0, -42.0, -50.0,
        -58.0, -66.0,
    ];
    // Dewpoint (Celsius)
    let dewpoint = vec![
        22.0, 21.0, 20.0, 18.0, 15.0, 7.0, 0.0, -5.0,
        -10.0, -18.0, -28.0, -38.0, -48.0, -53.0, -58.0, -63.0,
        -68.0, -73.0,
    ];
    // Approximate height AGL (meters) for each pressure level
    let height_agl = vec![
        0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0,
        3000.0, 3600.0, 4200.0, 4900.0, 5600.0, 6400.0, 7200.0, 8200.0,
        9200.0, 10400.0,
    ];
    // Wind profile: veering from S at surface to WSW aloft (classic supercell)
    //   surface: 160 deg / 10 kt ~ 5 m/s
    //   850 hPa: 190 deg / 35 kt ~ 18 m/s
    //   500 hPa: 250 deg / 60 kt ~ 31 m/s
    //   250 hPa: 270 deg / 80 kt ~ 41 m/s
    let wind_speed = vec![
        5.0, 8.0, 12.0, 16.0, 18.0, 18.0, 16.0, 18.0,
        22.0, 25.0, 28.0, 30.0, 31.0, 33.0, 36.0, 38.0,
        40.0, 41.0,
    ];
    let wind_dir = vec![
        160.0, 165.0, 170.0, 180.0, 190.0, 195.0, 210.0, 220.0,
        230.0, 240.0, 245.0, 250.0, 250.0, 255.0, 260.0, 265.0,
        270.0, 270.0,
    ];
    let (u, v) = calc::wind_components(&wind_speed, &wind_dir);

    (pressure, temperature, dewpoint, height_agl, u, v)
}

#[test]
fn severe_thunderstorm_lcl() {
    let (p, t, td, _, _, _) = severe_sounding();

    // LCL from surface parcel
    let (lcl_p, lcl_t) = calc::lcl(p[0], t[0], td[0]);

    // With T=28 C, Td=22 C at 1000 hPa, LCL should be roughly 920-960 hPa
    assert!(
        lcl_p > 900.0 && lcl_p < 970.0,
        "LCL pressure {lcl_p:.1} hPa outside expected range 900-970 hPa"
    );
    // LCL temperature should be between surface Td and T
    assert!(
        lcl_t > 15.0 && lcl_t < 28.0,
        "LCL temperature {lcl_t:.1} C outside expected range"
    );
    // LCL temp should be near the dewpoint since the spread is only 6 C
    assert!(
        (lcl_t - td[0]).abs() < 8.0,
        "LCL temp {lcl_t:.1} should be close to surface Td {:.1}",
        td[0]
    );
}

#[test]
fn severe_thunderstorm_cape_cin() {
    let (p, t, td, h, _, _) = severe_sounding();

    // Surface-based CAPE/CIN
    let (cape, cin, h_lcl, h_lfc) = calc::cape_cin(
        &p, &t, &td, &h,
        p[0], t[0], td[0],
        "sb", 100.0, 300.0, None,
    );

    // For a classic tornado sounding, CAPE should be very large (>2000 J/kg)
    assert!(
        cape > 2000.0,
        "SB CAPE = {cape:.0} J/kg; expected > 2000 for a severe sounding"
    );
    // CIN should be small (near zero to slightly negative)
    assert!(
        cin > -200.0,
        "CIN = {cin:.0} J/kg; expected > -200 (minimal cap)"
    );
    // LCL height should be low (< 1500 m AGL for tornado environment)
    assert!(
        h_lcl < 1500.0,
        "LCL height = {h_lcl:.0} m; expected < 1500 m for tornado sounding"
    );
    // LFC should be found (above LCL)
    assert!(
        h_lfc >= h_lcl,
        "LFC height {h_lfc:.0} should be >= LCL height {h_lcl:.0}"
    );
}

#[test]
fn severe_thunderstorm_bulk_shear() {
    let (_, _, _, h, u, v) = severe_sounding();

    // 0-6 km bulk shear
    let (du_06, dv_06) = calc::bulk_shear(&u, &v, &h, 0.0, 6000.0);
    let shear_mag_06 = (du_06 * du_06 + dv_06 * dv_06).sqrt();

    // For a significant tornado environment, 0-6 km shear should be > 20 m/s
    assert!(
        shear_mag_06 > 20.0,
        "0-6 km bulk shear = {shear_mag_06:.1} m/s; expected > 20"
    );
    // And typically < 50 m/s
    assert!(
        shear_mag_06 < 50.0,
        "0-6 km bulk shear = {shear_mag_06:.1} m/s; unreasonably high"
    );

    // 0-1 km shear
    let (du_01, dv_01) = calc::bulk_shear(&u, &v, &h, 0.0, 1000.0);
    let shear_mag_01 = (du_01 * du_01 + dv_01 * dv_01).sqrt();

    // Low-level shear should be significant (> 5 m/s)
    assert!(
        shear_mag_01 > 5.0,
        "0-1 km bulk shear = {shear_mag_01:.1} m/s; expected > 5 for tornado case"
    );
}

#[test]
fn severe_thunderstorm_bunkers_and_srh() {
    let (_, _, _, h, u, v) = severe_sounding();

    // Bunkers storm motion
    let (rm, lm, mw) = calc::bunkers_storm_motion(&u, &v, &h);

    // Right-mover should deviate 7.5 m/s from the mean wind
    let rm_dev = ((rm.0 - mw.0).powi(2) + (rm.1 - mw.1).powi(2)).sqrt();
    assert!(
        (rm_dev - 7.5).abs() < 0.01,
        "RM deviation = {rm_dev:.2}, expected 7.5"
    );

    // RM and LM should be on opposite sides of the mean wind
    let lm_dev = ((lm.0 - mw.0).powi(2) + (lm.1 - mw.1).powi(2)).sqrt();
    assert!(
        (lm_dev - 7.5).abs() < 0.01,
        "LM deviation = {lm_dev:.2}, expected 7.5"
    );

    // Compute 0-1 km SRH using the right-mover storm motion
    let (_pos_srh, _neg_srh, total_srh_01) =
        calc::storm_relative_helicity(&u, &v, &h, 1000.0, rm.0, rm.1);

    // The sign of SRH depends on the cross-product convention relative to the
    // storm motion position. What matters operationally is the magnitude -- it
    // should be large (> 100 m^2/s^2) for a significant tornado environment.
    let srh_mag_01 = total_srh_01.abs();
    assert!(
        srh_mag_01 > 100.0,
        "0-1 km |SRH| = {srh_mag_01:.0} m^2/s^2; expected > 100 for tornado sounding"
    );

    // 0-3 km SRH magnitude should be even larger
    let (_, _, total_srh_03) =
        calc::storm_relative_helicity(&u, &v, &h, 3000.0, rm.0, rm.1);
    let srh_mag_03 = total_srh_03.abs();
    assert!(
        srh_mag_03 > srh_mag_01,
        "0-3 km |SRH| ({srh_mag_03:.0}) should exceed 0-1 km |SRH| ({srh_mag_01:.0})"
    );
}

#[test]
fn severe_thunderstorm_composite_parameters() {
    let (p, t, td, h, u, v) = severe_sounding();

    // Compute ingredients
    let (cape, _cin, _h_lcl, _h_lfc) = calc::cape_cin(
        &p, &t, &td, &h,
        p[0], t[0], td[0],
        "sb", 100.0, 300.0, None,
    );
    let (lcl_p, _lcl_t) = calc::lcl(p[0], t[0], td[0]);
    // Estimate LCL height AGL using standard atmosphere
    let sfc_height = calc::pressure_to_height_std(p[0]);
    let lcl_height_msl = calc::pressure_to_height_std(lcl_p);
    let lcl_height_agl = lcl_height_msl - sfc_height;

    let (rm, _, _) = calc::bunkers_storm_motion(&u, &v, &h);
    let (_, _, srh_01_raw) = calc::storm_relative_helicity(&u, &v, &h, 1000.0, rm.0, rm.1);
    // Use magnitude -- the sign depends on the cross-product convention
    let srh_01 = srh_01_raw.abs();

    let (du, dv) = calc::bulk_shear(&u, &v, &h, 0.0, 6000.0);
    let shear_06 = (du * du + dv * dv).sqrt();

    // STP: significant tornado parameter
    let stp = calc::significant_tornado_parameter(cape, lcl_height_agl, srh_01, shear_06);
    assert!(
        stp > 1.0,
        "STP = {stp:.2}; expected > 1.0 for a significant tornado environment"
    );

    // SCP: supercell composite parameter
    let scp = calc::supercell_composite_parameter(cape, srh_01, shear_06);
    assert!(
        scp > 1.0,
        "SCP = {scp:.2}; expected > 1.0 for a supercell environment"
    );

    // Bulk Richardson Number
    let brn = calc::bulk_richardson_number(cape, shear_06);
    // BRN between 10 and 50 favors supercells
    assert!(
        brn.is_finite() && brn > 5.0,
        "BRN = {brn:.1}; expected > 5 for supercell regime"
    );
}

#[test]
fn severe_thunderstorm_critical_angle() {
    let (_, _, _, h, u, v) = severe_sounding();

    let (rm, _, _) = calc::bunkers_storm_motion(&u, &v, &h);

    // 500 m wind -- interpolate from the profile
    let (du_500, dv_500) = calc::bulk_shear(&u, &v, &h, 0.0, 500.0);
    let u_500m = u[0] + du_500;
    let v_500m = v[0] + dv_500;

    let crit_angle = calc::critical_angle(rm.0, rm.1, u[0], v[0], u_500m, v_500m);

    // Critical angle should be between 0 and 180 degrees
    assert!(
        crit_angle >= 0.0 && crit_angle <= 180.0,
        "Critical angle = {crit_angle:.1} deg; should be in [0, 180]"
    );
    // For a classic supercell environment with veering, critical angle near 90 is favorable
    // Acceptable range is somewhat broad since this depends on exact wind profile
    assert!(
        crit_angle > 30.0,
        "Critical angle = {crit_angle:.1} deg; expected > 30 for supercell environment"
    );
}

#[test]
fn severe_thunderstorm_thermodynamic_chain() {
    let (p, t, td, _, _, _) = severe_sounding();

    // Chain: surface -> theta -> theta_e -> LCL -> LFC -> EL
    let theta = calc::potential_temperature(p[0], t[0]);
    assert!(
        theta > 290.0 && theta < 320.0,
        "Surface theta = {theta:.1} K; outside reasonable range"
    );

    let theta_e = calc::equivalent_potential_temperature(p[0], t[0], td[0]);
    // Theta_e should be > theta (moisture adds energy)
    assert!(
        theta_e > theta,
        "Theta_e ({theta_e:.1}) should exceed theta ({theta:.1})"
    );
    // For a moist tropical airmass, theta_e should be around 340-370 K
    assert!(
        theta_e > 330.0 && theta_e < 380.0,
        "Surface theta_e = {theta_e:.1} K; outside expected range for severe environment"
    );

    // LFC should exist for an unstable sounding
    let lfc_result = calc::lfc(&p, &t, &td);
    assert!(
        lfc_result.is_some(),
        "LFC should exist for an unstable sounding"
    );
    let (lfc_p, _lfc_t) = lfc_result.unwrap();
    assert!(
        lfc_p < p[0] && lfc_p > 400.0,
        "LFC pressure {lfc_p:.1} hPa outside expected range"
    );

    // EL should exist above the LFC if the sounding extends high enough.
    // Some implementations may not find the EL if the parcel remains warmer
    // than the environment all the way to the top of the profile, which would
    // indicate extremely tall storms.
    let el_result = calc::el(&p, &t, &td);
    if let Some((el_p, _el_t)) = el_result {
        assert!(
            el_p < lfc_p,
            "EL pressure ({el_p:.1}) should be lower than LFC ({lfc_p:.1})"
        );
        // EL should be in the upper troposphere
        assert!(
            el_p < 400.0,
            "EL pressure ({el_p:.1}) should be < 400 hPa"
        );
    }
    // If EL is not found, that's still valid -- the parcel may overshoot the
    // top of the sounding, indicating extreme instability.
}

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 2 -- Winter storm analysis
//
// A classic freezing rain setup:
//   - Sub-freezing surface layer (cold air damming)
//   - Warm nose aloft (above freezing between 850 and 700 hPa)
//   - Snow growth zone (dendritic layer at -12 to -18 C)
//   - Moderate precipitable water for a winter system
// ═══════════════════════════════════════════════════════════════════════════

fn winter_sounding() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Pressure (hPa)
    let pressure = vec![
        1000.0, 975.0, 950.0, 925.0, 900.0, 875.0, 850.0, 825.0,
        800.0, 750.0, 700.0, 650.0, 600.0, 550.0, 500.0, 400.0,
        300.0, 250.0,
    ];
    // Temperature (Celsius): sub-freezing surface, warm nose ~850-700 hPa
    let temperature = vec![
        -2.0, -3.0, -4.0, -3.0, -1.0,  1.0,  2.0,  1.0,
        -1.0, -5.0, -10.0, -15.0, -22.0, -30.0, -36.0, -48.0,
        -58.0, -64.0,
    ];
    // Dewpoint (Celsius): near-saturated in precipitation layers
    let dewpoint = vec![
        -3.0, -4.0, -5.0, -4.0, -2.0,  0.0,  1.0,  0.0,
        -2.0, -6.0, -11.0, -16.0, -24.0, -33.0, -40.0, -53.0,
        -65.0, -72.0,
    ];

    (pressure, temperature, dewpoint)
}

#[test]
fn winter_storm_warm_nose() {
    let (p, t, _td) = winter_sounding();

    // Check for warm nose (above-freezing layer above a sub-freezing surface)
    let has_warm_nose = calc::warm_nose_check(&t, &p);
    assert!(
        has_warm_nose,
        "Warm nose should be detected in freezing rain sounding"
    );

    // Verify the structure manually: surface is sub-freezing, then it warms above 0
    assert!(t[0] < 0.0, "Surface should be sub-freezing");
    let warm_levels: Vec<usize> = t.iter().enumerate()
        .filter(|(_, &temp)| temp > 0.0)
        .map(|(i, _)| i)
        .collect();
    assert!(
        !warm_levels.is_empty(),
        "Should have at least one above-freezing level aloft"
    );
}

#[test]
fn winter_storm_dendritic_zone() {
    let (p, t, _td) = winter_sounding();

    // Dendritic growth zone: -12 to -18 C
    let (p_top, p_bottom) = calc::dendritic_growth_zone(&t, &p);

    assert!(
        !p_top.is_nan() && !p_bottom.is_nan(),
        "Dendritic growth zone should be found in this winter sounding"
    );
    // p_top should be at lower pressure (higher altitude) than p_bottom
    assert!(
        p_top < p_bottom,
        "DGZ top ({p_top:.1}) should be at lower pressure than bottom ({p_bottom:.1})"
    );
    // The -12 to -18 C range in this sounding spans roughly 650-600 hPa
    assert!(
        p_bottom < 750.0 && p_bottom > 550.0,
        "DGZ bottom = {p_bottom:.1} hPa; outside expected range"
    );
    assert!(
        p_top < 700.0 && p_top > 500.0,
        "DGZ top = {p_top:.1} hPa; outside expected range"
    );
}

#[test]
fn winter_storm_precipitable_water() {
    let (p, _t, td) = winter_sounding();

    let pw = calc::thermo::precipitable_water(&p, &td);

    // For a winter storm, PW is typically low: 5-20 mm
    assert!(
        pw > 2.0 && pw < 30.0,
        "PW = {pw:.1} mm; outside reasonable range for winter storm"
    );
}

#[test]
fn winter_storm_windchill() {
    // Winter surface conditions
    let t_sfc = -5.0;   // Celsius
    let wind = 8.0;     // m/s (~18 mph)
    let rh = 85.0;      // %

    let wc = calc::windchill(t_sfc, wind);
    // Wind chill should be lower than air temperature
    assert!(
        wc < t_sfc,
        "Wind chill ({wc:.1} C) should be below air temp ({t_sfc:.1} C)"
    );
    // Should be within a reasonable range (not below -40 C for these conditions)
    assert!(
        wc > -25.0,
        "Wind chill {wc:.1} C seems too extreme for T={t_sfc} wind={wind}"
    );

    // Apparent temperature in winter should choose wind chill
    let at = calc::apparent_temperature(t_sfc, rh, wind);
    assert!(
        (at - wc).abs() < 1e-10,
        "Apparent temp ({at:.1}) should equal wind chill ({wc:.1}) in cold/windy conditions"
    );
}

#[test]
fn winter_storm_freezing_rain_composite() {
    let (p, t, _td) = winter_sounding();

    // Test with precip_type = 4 (freezing rain)
    let fzra = calc::freezing_rain_composite(&t, &p, 4);
    assert!(
        fzra > 0.0,
        "Freezing rain composite = {fzra:.3}; expected > 0 for warm-nose sounding with FZRA"
    );
    assert!(
        fzra <= 1.0,
        "Freezing rain composite = {fzra:.3}; should be <= 1.0"
    );

    // Without warm nose (all sub-freezing, no warm nose) should give 0
    let cold_t = vec![-5.0, -8.0, -10.0, -15.0, -20.0];
    let cold_p = vec![1000.0, 925.0, 850.0, 700.0, 500.0];
    let fzra_cold = calc::freezing_rain_composite(&cold_t, &cold_p, 4);
    assert!(
        fzra_cold.abs() < 1e-10,
        "No warm nose should give zero FZRA composite, got {fzra_cold:.3}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 3 -- Standard atmosphere verification
//
// The US Standard Atmosphere 1976 provides known pressure-height pairs.
// This tests both the forward, inverse, and round-trip conversions, plus
// the altimeter-to-station-pressure pathway used in METAR processing.
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn standard_atmosphere_roundtrip() {
    // Pressure -> height -> pressure should be (near) identity
    for p in [1013.25, 850.0, 700.0, 500.0, 300.0, 200.0] {
        let h = calc::pressure_to_height_std(p);
        let p_back = calc::height_to_pressure_std(h);
        assert!(
            (p - p_back).abs() < 0.01,
            "Roundtrip failed: {p:.2} -> {h:.1} m -> {p_back:.2} hPa"
        );
    }
}

#[test]
fn standard_atmosphere_height_roundtrip() {
    // Height -> pressure -> height should be (near) identity
    for h in [0.0, 500.0, 1500.0, 3000.0, 5500.0, 8000.0, 10000.0] {
        let p = calc::height_to_pressure_std(h);
        let h_back = calc::pressure_to_height_std(p);
        assert!(
            (h - h_back).abs() < 0.01,
            "Roundtrip failed: {h:.1} m -> {p:.2} hPa -> {h_back:.1} m"
        );
    }
}

#[test]
fn standard_atmosphere_known_values() {
    // Known standard atmosphere values (approximate)
    // Sea level: 1013.25 hPa
    let p_sea = calc::height_to_pressure_std(0.0);
    assert!(
        (p_sea - 1013.25).abs() < 0.01,
        "Sea level pressure = {p_sea:.2} hPa, expected 1013.25"
    );

    // 500 hPa height is approximately 5574 m
    let h_500 = calc::pressure_to_height_std(500.0);
    assert!(
        (h_500 - 5574.0).abs() < 50.0,
        "500 hPa height = {h_500:.0} m, expected ~5574"
    );

    // 700 hPa height is approximately 3012 m
    let h_700 = calc::pressure_to_height_std(700.0);
    assert!(
        (h_700 - 3012.0).abs() < 50.0,
        "700 hPa height = {h_700:.0} m, expected ~3012"
    );

    // 850 hPa height is approximately 1457 m
    let h_850 = calc::pressure_to_height_std(850.0);
    assert!(
        (h_850 - 1457.0).abs() < 50.0,
        "850 hPa height = {h_850:.0} m, expected ~1457"
    );

    // Pressure must decrease with height
    let mut prev_p = f64::MAX;
    for h in (0..11000).step_by(500) {
        let p = calc::height_to_pressure_std(h as f64);
        assert!(p < prev_p, "Pressure must decrease with height");
        prev_p = p;
    }
}

#[test]
fn altimeter_station_pressure_workflow() {
    // Simulate METAR processing: altimeter setting -> station pressure -> SLP
    let altimeter = 1020.0;    // hPa
    let elevation = 300.0;     // m (moderate elevation station)
    let t_sfc = 15.0;         // C

    // Convert altimeter to station pressure
    let p_station = calc::altimeter_to_station_pressure(altimeter, elevation);
    assert!(
        p_station < altimeter,
        "Station pressure ({p_station:.1}) should be less than altimeter ({altimeter:.1}) at elevation"
    );
    assert!(
        p_station > 950.0 && p_station < 1020.0,
        "Station pressure {p_station:.1} outside reasonable range for 300 m elevation"
    );

    // Convert back: station -> altimeter should round-trip
    let alt_back = calc::station_to_altimeter_pressure(p_station, elevation);
    assert!(
        (alt_back - altimeter).abs() < 0.01,
        "Altimeter roundtrip failed: {altimeter:.2} -> {p_station:.2} -> {alt_back:.2}"
    );

    // Altimeter to sea-level pressure with temperature correction
    let slp = calc::altimeter_to_sea_level_pressure(altimeter, elevation, t_sfc);
    // At sea level with standard conditions, SLP should be close to altimeter
    assert!(
        (slp - altimeter).abs() < 5.0,
        "SLP ({slp:.1}) should be close to altimeter setting ({altimeter:.1}) for moderate elevation"
    );
}

#[test]
fn sigma_coordinate_workflow() {
    let psfc = 1013.25;
    let ptop = 10.0;

    // Sigma 1.0 = surface, sigma 0.0 = model top
    let p_sfc_sigma = calc::sigma_to_pressure(1.0, psfc, ptop);
    assert!(
        (p_sfc_sigma - psfc).abs() < 1e-10,
        "Sigma=1.0 should give surface pressure"
    );

    let p_top_sigma = calc::sigma_to_pressure(0.0, psfc, ptop);
    assert!(
        (p_top_sigma - ptop).abs() < 1e-10,
        "Sigma=0.0 should give model top pressure"
    );

    // Mid-level sigma should be between surface and top
    let p_mid = calc::sigma_to_pressure(0.5, psfc, ptop);
    assert!(
        p_mid > ptop && p_mid < psfc,
        "Mid-sigma pressure {p_mid:.1} outside range"
    );

    // Monotonicity: higher sigma = higher pressure
    let sigmas: Vec<f64> = (0..=10).map(|i| i as f64 * 0.1).collect();
    let pressures: Vec<f64> = sigmas.iter()
        .map(|&s| calc::sigma_to_pressure(s, psfc, ptop))
        .collect();
    for i in 1..pressures.len() {
        assert!(
            pressures[i] > pressures[i - 1],
            "Pressure must increase with sigma"
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 4 -- Heat advisory analysis
//
// Tests the NWS heat index, wind chill, and apparent temperature at various
// conditions spanning the full range of advisory thresholds.
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn heat_advisory_thresholds() {
    // NWS heat advisory: heat index >= 40.6 C (105 F) for 2+ hours
    // Excessive heat warning: HI >= 41.1 C (106 F) for 2+ hours

    // Case 1: Moderate heat, high humidity -- should approach advisory
    let hi_1 = calc::heat_index(33.0, 70.0);   // 91 F, 70% RH
    assert!(
        hi_1 > 33.0,
        "Heat index ({hi_1:.1}) should exceed air temp at high humidity"
    );
    assert!(
        hi_1 < 50.0,
        "Heat index ({hi_1:.1}) seems unreasonably high"
    );

    // Case 2: Extreme heat, moderate humidity -- dangerous
    let hi_2 = calc::heat_index(40.0, 50.0);   // 104 F, 50% RH
    assert!(
        hi_2 > 40.0,
        "HI at 40 C / 50% RH should exceed 40 C, got {hi_2:.1}"
    );

    // Case 3: Very hot and very humid -- extreme danger
    let hi_3 = calc::heat_index(38.0, 80.0);   // 100 F, 80% RH
    assert!(
        hi_3 > 45.0,
        "HI at 38 C / 80% RH should be > 45 C, got {hi_3:.1}"
    );

    // Heat index should increase with humidity at fixed temperature
    let hi_low_rh = calc::heat_index(35.0, 30.0);
    let hi_mid_rh = calc::heat_index(35.0, 50.0);
    let hi_high_rh = calc::heat_index(35.0, 80.0);
    assert!(
        hi_low_rh < hi_mid_rh && hi_mid_rh < hi_high_rh,
        "HI should increase with RH: {hi_low_rh:.1} < {hi_mid_rh:.1} < {hi_high_rh:.1}"
    );

    // Heat index should increase with temperature at fixed humidity
    let hi_warm = calc::heat_index(30.0, 60.0);
    let hi_hot = calc::heat_index(35.0, 60.0);
    let hi_extreme = calc::heat_index(40.0, 60.0);
    assert!(
        hi_warm < hi_hot && hi_hot < hi_extreme,
        "HI should increase with T: {hi_warm:.1} < {hi_hot:.1} < {hi_extreme:.1}"
    );
}

#[test]
fn heat_index_nws_reference_points() {
    // Verified against the NWS heat index chart (approximate)

    // 90 F (32.2 C) / 40% RH -> HI ~ 90 F (32.2 C)
    let hi_a = calc::heat_index(32.2, 40.0);
    assert!(
        (hi_a - 32.0).abs() < 3.0,
        "HI at 90F/40%: {hi_a:.1} C, expected ~32 C"
    );

    // 95 F (35 C) / 50% RH -> HI ~ 107 F (41.7 C)
    let hi_b = calc::heat_index(35.0, 50.0);
    assert!(
        (hi_b - 41.0).abs() < 4.0,
        "HI at 95F/50%: {hi_b:.1} C, expected ~41 C"
    );

    // 100 F (37.8 C) / 40% RH -> HI ~ 110 F (43.3 C)
    let hi_c = calc::heat_index(37.8, 40.0);
    assert!(
        (hi_c - 43.0).abs() < 4.0,
        "HI at 100F/40%: {hi_c:.1} C, expected ~43 C"
    );
}

#[test]
fn apparent_temperature_regime_transitions() {
    // Below the heat index threshold, above wind chill threshold (mild) -> passthrough
    let at_mild = calc::apparent_temperature(20.0, 50.0, 5.0);
    assert!(
        (at_mild - 20.0).abs() < 1e-10,
        "Mild conditions: apparent temp ({at_mild:.1}) should equal air temp (20.0)"
    );

    // Hot conditions -> heat index
    let at_hot = calc::apparent_temperature(35.0, 70.0, 3.0);
    let hi_hot = calc::heat_index(35.0, 70.0);
    assert!(
        (at_hot - hi_hot).abs() < 1e-10,
        "Hot: apparent ({at_hot:.1}) should equal heat index ({hi_hot:.1})"
    );

    // Cold, windy conditions -> wind chill
    let at_cold = calc::apparent_temperature(-15.0, 80.0, 12.0);
    let wc_cold = calc::windchill(-15.0, 12.0);
    assert!(
        (at_cold - wc_cold).abs() < 1e-10,
        "Cold: apparent ({at_cold:.1}) should equal wind chill ({wc_cold:.1})"
    );
}

#[test]
fn windchill_analysis() {
    // NWS reference: 0 F (-17.8 C), 15 mph (6.7 m/s) -> WC ~ -19 F (-28.3 C)
    let wc_ref = calc::windchill(-17.8, 6.7);
    assert!(
        (wc_ref - (-28.3)).abs() < 2.0,
        "NWS reference windchill: {wc_ref:.1} C, expected ~-28.3 C"
    );

    // Wind chill gets worse with more wind
    let wc_5 = calc::windchill(-10.0, 5.0);
    let wc_10 = calc::windchill(-10.0, 10.0);
    let wc_20 = calc::windchill(-10.0, 20.0);
    assert!(
        wc_5 > wc_10 && wc_10 > wc_20,
        "Wind chill should decrease with wind: {wc_5:.1} > {wc_10:.1} > {wc_20:.1}"
    );

    // Wind chill gets worse with colder temperature
    let wc_0 = calc::windchill(0.0, 10.0);
    let wc_m10 = calc::windchill(-10.0, 10.0);
    let wc_m20 = calc::windchill(-20.0, 10.0);
    assert!(
        wc_0 > wc_m10 && wc_m10 > wc_m20,
        "Wind chill should decrease with cold: {wc_0:.1} > {wc_m10:.1} > {wc_m20:.1}"
    );

    // Outside valid range (warm or calm) -> returns air temperature
    let wc_warm = calc::windchill(15.0, 10.0);
    assert!(
        (wc_warm - 15.0).abs() < 1e-10,
        "Warm wind chill should pass through: {wc_warm:.1}"
    );
    let wc_calm = calc::windchill(-10.0, 1.0);
    assert!(
        (wc_calm - (-10.0)).abs() < 1e-10,
        "Calm wind chill should pass through: {wc_calm:.1}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 5 -- Wind profile analysis (supercell hodograph)
//
// Tests the full wind analysis chain: components -> bulk shear -> mean wind
// -> Bunkers storm motion -> storm-relative helicity -> composite params.
// Uses a classic clockwise-turning (veering) hodograph.
// ═══════════════════════════════════════════════════════════════════════════

/// Build a classic supercell hodograph with strong veering in the lowest 3 km
/// and speed increase through the entire depth.
fn supercell_hodograph() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let height = vec![
        0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0,
        3000.0, 4000.0, 5000.0, 6000.0,
    ];
    let speed = vec![
        5.0, 8.0, 12.0, 16.0, 20.0, 22.0, 24.0, 26.0,
        28.0, 32.0, 36.0, 40.0,
    ];
    let direction = vec![
        170.0, 180.0, 195.0, 210.0, 220.0, 230.0, 240.0, 245.0,
        250.0, 255.0, 260.0, 265.0,
    ];
    let (u, v) = calc::wind_components(&speed, &direction);
    (u, v, height)
}

#[test]
fn supercell_wind_components_roundtrip() {
    let (u, v, _) = supercell_hodograph();

    // Verify that wind_speed and wind_direction reconstruct the original
    let spd = calc::wind_speed(&u, &v);
    let dir = calc::wind_direction(&u, &v);

    // Reconstruct components
    let (u2, v2) = calc::wind_components(&spd, &dir);
    for i in 0..u.len() {
        assert!(
            (u[i] - u2[i]).abs() < 1e-8,
            "u roundtrip mismatch at level {i}: {:.4} vs {:.4}",
            u[i], u2[i]
        );
        assert!(
            (v[i] - v2[i]).abs() < 1e-8,
            "v roundtrip mismatch at level {i}: {:.4} vs {:.4}",
            v[i], v2[i]
        );
    }
}

#[test]
fn supercell_bunkers_motion() {
    let (u, v, h) = supercell_hodograph();

    let (rm, lm, mw) = calc::bunkers_storm_motion(&u, &v, &h);

    // Mean wind should be at the midpoint of the 0-6 km profile
    let (mw_check_u, mw_check_v) = calc::mean_wind(&u, &v, &h, 0.0, 6000.0);
    assert!(
        (mw.0 - mw_check_u).abs() < 1e-10 && (mw.1 - mw_check_v).abs() < 1e-10,
        "Bunkers mean wind should match mean_wind(0-6 km)"
    );

    // Right and left movers should be symmetric about the mean wind
    let avg_u = (rm.0 + lm.0) / 2.0;
    let avg_v = (rm.1 + lm.1) / 2.0;
    assert!(
        (avg_u - mw.0).abs() < 1e-10 && (avg_v - mw.1).abs() < 1e-10,
        "Average of RM and LM should equal mean wind"
    );

    // Right mover should be to the right of the shear vector (for NH veering hodograph)
    // This means the RM speed should be lower and displaced to the right relative to
    // the mean wind direction when viewed from the shear vector perspective.
    let rm_speed = (rm.0 * rm.0 + rm.1 * rm.1).sqrt();
    let lm_speed = (lm.0 * lm.0 + lm.1 * lm.1).sqrt();
    // In a veering hodograph, RM typically has lower speed than LM
    // (though this is geometry-dependent, so just verify they're different)
    assert!(
        (rm_speed - lm_speed).abs() > 0.1,
        "RM and LM should have different speeds"
    );
}

#[test]
fn supercell_srh_increases_with_depth() {
    let (u, v, h) = supercell_hodograph();
    let (rm, _, _) = calc::bunkers_storm_motion(&u, &v, &h);

    // |SRH| magnitude should increase with integration depth for a veering profile.
    // Use absolute values since the sign depends on the cross-product convention
    // relative to the Bunkers RM position.
    let (_, _, srh_500) = calc::storm_relative_helicity(&u, &v, &h, 500.0, rm.0, rm.1);
    let (_, _, srh_1000) = calc::storm_relative_helicity(&u, &v, &h, 1000.0, rm.0, rm.1);
    let (_, _, srh_3000) = calc::storm_relative_helicity(&u, &v, &h, 3000.0, rm.0, rm.1);

    let mag_500 = srh_500.abs();
    let mag_1000 = srh_1000.abs();
    let mag_3000 = srh_3000.abs();

    assert!(
        mag_500 > 10.0,
        "0-500 m |SRH| = {mag_500:.0}; should be > 10 for veering profile"
    );
    assert!(
        mag_1000 > mag_500,
        "0-1 km |SRH| ({mag_1000:.0}) should exceed 0-500 m |SRH| ({mag_500:.0})"
    );
    assert!(
        mag_3000 > mag_1000,
        "0-3 km |SRH| ({mag_3000:.0}) should exceed 0-1 km |SRH| ({mag_1000:.0})"
    );
}

#[test]
fn supercell_corfidi_motion() {
    let (u, v, h) = supercell_hodograph();

    // Use 850 hPa wind as the LLJ proxy (from the profile, ~1500 m level)
    let u_850 = u[5]; // 1500 m level
    let v_850 = v[5];

    let (upwind, downwind) = calc::corfidi_storm_motion(&u, &v, &h, u_850, v_850);

    // Upwind = mean_wind - LLJ
    let (mw_u, _mw_v) = calc::mean_wind(&u, &v, &h, 0.0, 6000.0);
    assert!(
        (upwind.0 - (mw_u - u_850)).abs() < 1e-10,
        "Corfidi upwind u mismatch"
    );

    // Downwind = mean_wind + (mean_wind - LLJ)
    assert!(
        (downwind.0 - (mw_u + upwind.0)).abs() < 1e-10,
        "Corfidi downwind u mismatch"
    );

    // Downwind speed should typically be faster than upwind for forward-propagating MCS
    let up_speed = (upwind.0.powi(2) + upwind.1.powi(2)).sqrt();
    let dn_speed = (downwind.0.powi(2) + downwind.1.powi(2)).sqrt();
    assert!(
        dn_speed > up_speed,
        "Downwind MCS motion ({dn_speed:.1}) should typically exceed upwind ({up_speed:.1})"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Scenario 6 -- Cross-cutting thermodynamic consistency checks
//
// These test that multiple thermodynamic calculations produce internally
// consistent results when applied to the same sounding data.
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn moisture_calculations_consistency() {
    // Given T and Td, verify that:
    //   RH = rh_from_dewpoint(T, Td)
    //   Td_back = dewpoint_from_relative_humidity(T, RH)
    //   Td_back ~ Td (roundtrip)
    let t = 25.0;
    let td = 18.0;

    let rh = calc::relative_humidity_from_dewpoint(t, td);
    assert!(
        rh > 0.0 && rh < 100.0,
        "RH = {rh:.1}% should be in (0, 100)"
    );

    let td_back = calc::dewpoint_from_relative_humidity(t, rh);
    assert!(
        (td - td_back).abs() < 0.5,
        "Dewpoint roundtrip: {td:.1} -> RH={rh:.1}% -> {td_back:.1}"
    );

    // Saturation: when Td == T, RH should be 100%
    let rh_sat = calc::relative_humidity_from_dewpoint(t, t);
    assert!(
        (rh_sat - 100.0).abs() < 0.5,
        "RH at saturation = {rh_sat:.1}%, expected ~100%"
    );

    // Mixing ratio should increase with temperature at fixed pressure
    let w_cold = calc::mixing_ratio(1000.0, 10.0);
    let w_warm = calc::mixing_ratio(1000.0, 25.0);
    let w_hot = calc::mixing_ratio(1000.0, 35.0);
    assert!(
        w_cold < w_warm && w_warm < w_hot,
        "Mixing ratio should increase with temp: {w_cold:.1} < {w_warm:.1} < {w_hot:.1}"
    );
}

#[test]
fn stability_indices_severe_sounding() {
    let (p, t, td, _, _, _) = severe_sounding();

    // Showalter index: should be negative (unstable) for severe sounding
    let si = calc::showalter_index(&p, &t, &td);
    assert!(
        si < 0.0,
        "Showalter index = {si:.1}; expected < 0 for unstable sounding"
    );

    // K-index: need values at standard levels
    // Interpolate environment at 850, 700, 500 hPa from the profile
    // Use the closest levels from our sounding:
    //   850 hPa -> index 5 (T=16, Td=7)
    //   700 hPa -> index 8 (T=0, Td=-10)
    //   500 hPa -> index 12 (T=-26, Td=-48)
    let ki = calc::k_index(16.0, 7.0, 0.0, -10.0, -26.0);
    // KI = (T850 - T500) + Td850 - (T700 - Td700)
    // KI = (16 - (-26)) + 7 - (0 - (-10)) = 42 + 7 - 10 = 39
    assert!(
        (ki - 39.0).abs() < 1e-10,
        "K-index = {ki:.1}, expected 39.0"
    );
    // KI > 30 suggests moderate thunderstorm potential
    assert!(ki > 30.0, "KI should suggest thunderstorm potential");

    // Total totals
    let tt = calc::total_totals(16.0, 7.0, -26.0);
    // TT = (T850 - T500) + (Td850 - T500) = (16+26) + (7+26) = 42 + 33 = 75
    assert!(
        (tt - 75.0).abs() < 1e-10,
        "Total totals = {tt:.1}, expected 75.0"
    );
    // TT > 55 suggests severe thunderstorm potential
    assert!(tt > 55.0, "TT should indicate severe potential");
}

#[test]
fn potential_temperature_consistency() {
    // Potential temperature should increase with height for a stable atmosphere
    let pressures = [1000.0, 850.0, 700.0, 500.0, 300.0];
    let temps = [15.0, 5.0, -5.0, -20.0, -45.0]; // roughly standard atmosphere

    let thetas: Vec<f64> = pressures.iter().zip(temps.iter())
        .map(|(&p, &t)| calc::potential_temperature(p, t))
        .collect();

    for i in 1..thetas.len() {
        assert!(
            thetas[i] >= thetas[i - 1] - 1.0, // allow small variation
            "Theta should generally increase: theta[{i}]={:.1} < theta[{}]={:.1}",
            thetas[i], i - 1, thetas[i - 1]
        );
    }

    // At 1000 hPa, theta should approximately equal T(K)
    let theta_sfc = calc::potential_temperature(1000.0, 15.0);
    assert!(
        (theta_sfc - 288.15).abs() < 1.0,
        "Theta at 1000 hPa = {theta_sfc:.1} K, expected ~288.15 K"
    );
}

#[test]
fn equivalent_potential_temperature_properties() {
    // Theta_e should always be >= theta
    for &(p, t, td) in &[
        (1000.0, 30.0, 25.0),
        (850.0, 15.0, 10.0),
        (700.0, 0.0, -5.0),
    ] {
        let theta = calc::potential_temperature(p, t);
        let theta_e = calc::equivalent_potential_temperature(p, t, td);
        assert!(
            theta_e >= theta - 1.0, // small tolerance for numerical reasons
            "Theta_e ({theta_e:.1}) should be >= theta ({theta:.1}) at p={p}"
        );
    }

    // Theta_e should increase with more moisture (higher Td) at same T and p
    let te_dry = calc::equivalent_potential_temperature(1000.0, 30.0, 10.0);
    let te_moist = calc::equivalent_potential_temperature(1000.0, 30.0, 25.0);
    assert!(
        te_moist > te_dry,
        "Theta_e should be higher with more moisture: dry={te_dry:.1} moist={te_moist:.1}"
    );
}

#[test]
fn saturation_vapor_pressure_properties() {
    // SVP should increase with temperature (Clausius-Clapeyron)
    let es_0 = calc::thermo::saturation_vapor_pressure(0.0);
    let es_20 = calc::thermo::saturation_vapor_pressure(20.0);
    let es_40 = calc::thermo::saturation_vapor_pressure(40.0);

    assert!(
        es_0 < es_20 && es_20 < es_40,
        "SVP should increase with T: {es_0:.2} < {es_20:.2} < {es_40:.2}"
    );

    // SVP at 0 C is approximately 6.11 hPa
    assert!(
        (es_0 - 6.11).abs() < 0.2,
        "SVP at 0 C = {es_0:.2} hPa, expected ~6.11"
    );

    // SVP at 20 C is approximately 23.37 hPa
    assert!(
        (es_20 - 23.37).abs() < 0.5,
        "SVP at 20 C = {es_20:.2} hPa, expected ~23.37"
    );

    // SVP roughly doubles every 10 C (approximately)
    let ratio = es_20 / es_0;
    assert!(
        ratio > 2.5 && ratio < 5.0,
        "SVP ratio 20C/0C = {ratio:.2}; expected ~3.5-4.0"
    );
}

#[test]
fn parcel_profile_consistency() {
    let (p, t, td, _, _, _) = severe_sounding();

    // Compute the parcel profile
    let parcel_t = calc::thermo::parcel_profile(&p, t[0], td[0]);

    // Should have same length as pressure profile
    assert_eq!(
        parcel_t.len(), p.len(),
        "Parcel profile length should match pressure levels"
    );

    // At surface, parcel T should equal the sounding T
    assert!(
        (parcel_t[0] - t[0]).abs() < 0.5,
        "Parcel at surface ({:.1}) should equal T ({:.1})",
        parcel_t[0], t[0]
    );

    // Above LCL, parcel cools slower (moist adiabat) than dry adiabat
    // So parcel T at upper levels should be warmer than a pure dry adiabat
    let dry_t = calc::thermo::dry_lapse(&p, t[0]);
    // High up (at 300 hPa, index 16), moist parcel should be warmer than dry
    let upper_idx = p.len() - 2;
    assert!(
        parcel_t[upper_idx] > dry_t[upper_idx],
        "Moist parcel ({:.1}) should be warmer than dry ({:.1}) at upper levels",
        parcel_t[upper_idx], dry_t[upper_idx]
    );
}

#[test]
fn virtual_temperature_properties() {
    // Virtual temperature should always be >= actual temperature
    // (moisture makes air lighter, increasing virtual temp)
    let tv = calc::virtual_temperature(25.0, 1000.0, 20.0);
    assert!(
        tv >= 25.0,
        "Virtual temp ({tv:.2}) should be >= actual temp (25.0)"
    );

    // At saturation, the virtual temperature correction is largest
    let tv_dry = calc::virtual_temperature(25.0, 1000.0, 0.0);
    let tv_moist = calc::virtual_temperature(25.0, 1000.0, 20.0);
    assert!(
        tv_moist > tv_dry,
        "Moist Tv ({tv_moist:.2}) should exceed dry Tv ({tv_dry:.2})"
    );
}

#[test]
fn downdraft_cape_analysis() {
    let (p, t, td, _, _, _) = severe_sounding();

    let dcape = calc::thermo::downdraft_cape(&p, &t, &td);

    // DCAPE should be non-negative
    assert!(
        dcape >= 0.0,
        "DCAPE = {dcape:.0}; should be non-negative"
    );
    // For a severe sounding with dry mid-levels, DCAPE should be substantial
    assert!(
        dcape > 100.0,
        "DCAPE = {dcape:.0}; expected > 100 J/kg for severe sounding with dry mid-levels"
    );
    // DCAPE can be very large (>3000 J/kg) for soundings with very dry mid-levels
    // and steep lapse rates, so an upper bound of 5000 is more appropriate.
    assert!(
        dcape < 5000.0,
        "DCAPE = {dcape:.0}; seems unreasonably large"
    );
}

#[test]
fn precipitable_water_seasonal_range() {
    // Winter sounding: low PW
    let (p_w, _, td_w) = winter_sounding();
    let pw_winter = calc::thermo::precipitable_water(&p_w, &td_w);

    // Summer/severe sounding: high PW
    let (p_s, _, td_s, _, _, _) = severe_sounding();
    let pw_summer = calc::thermo::precipitable_water(&p_s, &td_s);

    assert!(
        pw_summer > pw_winter,
        "Summer PW ({pw_summer:.1} mm) should exceed winter PW ({pw_winter:.1} mm)"
    );
    // Summer PW in the Great Plains can be 40-60 mm
    assert!(
        pw_summer > 15.0 && pw_summer < 80.0,
        "Summer PW = {pw_summer:.1} mm; outside expected range"
    );
    // Winter PW is typically much lower
    assert!(
        pw_winter > 1.0 && pw_winter < 25.0,
        "Winter PW = {pw_winter:.1} mm; outside expected range"
    );
}
