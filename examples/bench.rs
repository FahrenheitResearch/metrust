//! Quick wall-clock benchmarks for metrust calculations.
//!
//! Run with:
//!     cargo run --example bench --release
//!
//! All times are measured with `Instant::now()` and `black_box` to prevent
//! the compiler from optimizing away the computations.

use std::hint::black_box;
use std::time::Instant;

use metrust::calc;
use metrust::calc::smooth::smooth_gaussian;
use metrust::interpolate::interpolate_1d;

// ── Helpers ──────────────────────────────────────────────────────────

fn bench<F: FnMut()>(name: &str, iterations: u64, mut f: F) -> f64 {
    // Warmup
    f();
    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let elapsed = start.elapsed();
    let ms_per_iter = elapsed.as_secs_f64() * 1000.0 / iterations as f64;
    ms_per_iter
}

fn fmt(ms: f64) -> String {
    let ns = ms * 1_000_000.0;
    if ns < 1000.0 {
        format!("{:.1} ns", ns)
    } else if ms < 1.0 {
        format!("{:.4} ms", ms)
    } else {
        format!("{:.2} ms", ms)
    }
}

// ── Simple LCG PRNG (no external deps needed) ───────────────────────

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn randn(&mut self) -> f64 {
        // Box-Muller
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn main() {
    let mut results: Vec<(String, f64)> = Vec::new();

    println!("{}", "=".repeat(72));
    println!("BENCHMARK: metrust (Rust) -- cargo run --example bench --release");
    println!("{}", "=".repeat(72));
    println!();

    // ═══════════════════════════════════════════════════════════════════
    // 1. SCALAR THERMODYNAMICS
    // ═══════════════════════════════════════════════════════════════════
    println!("{}", "-".repeat(72));
    println!("SCALAR THERMODYNAMICS");
    println!("{}", "-".repeat(72));

    let t = bench("potential_temperature", 10_000_000, || {
        black_box(calc::potential_temperature(black_box(850.0), black_box(20.0)));
    });
    println!("  {:40}  {}", "potential_temperature (scalar)", fmt(t));
    results.push(("potential_temperature (scalar)".into(), t));

    let t = bench("saturation_vapor_pressure", 10_000_000, || {
        black_box(calc::saturation_vapor_pressure(black_box(25.0)));
    });
    println!("  {:40}  {}", "saturation_vapor_pressure (scalar)", fmt(t));
    results.push(("saturation_vapor_pressure (scalar)".into(), t));

    let t = bench("dewpoint_from_rh", 10_000_000, || {
        black_box(calc::dewpoint_from_relative_humidity(black_box(25.0), black_box(60.0)));
    });
    println!("  {:40}  {}", "dewpoint_from_rh (scalar)", fmt(t));
    results.push(("dewpoint_from_rh (scalar)".into(), t));

    let t = bench("equivalent_potential_temperature", 10_000_000, || {
        black_box(calc::equivalent_potential_temperature(black_box(850.0), black_box(20.0), black_box(15.0)));
    });
    println!("  {:40}  {}", "equivalent_potential_temperature", fmt(t));
    results.push(("equivalent_potential_temperature".into(), t));

    // ═══════════════════════════════════════════════════════════════════
    // 2. CAPE/CIN
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("CAPE/CIN (SOUNDING PROFILE)");
    println!("{}", "-".repeat(72));

    let n = 100;
    let p_prof: Vec<f64> = (0..n).map(|i| 1000.0 - i as f64 * 9.0).collect();
    let t_prof: Vec<f64> = (0..n).map(|i| 25.0 - i as f64 * 0.85).collect();
    let td_prof: Vec<f64> = (0..n).map(|i| 20.0 - i as f64 * 0.85).collect();
    let h_prof: Vec<f64> = (0..n).map(|i| i as f64 * 160.0).collect();

    let t = bench("cape_cin 100-level", 1000, || {
        black_box(calc::cape_cin(
            &p_prof, &t_prof, &td_prof, &h_prof,
            1000.0, 25.0, 20.0, "sb", 100.0, 300.0, None,
        ));
    });
    println!("  {:40}  {}", "cape_cin (100 levels)", fmt(t));
    results.push(("cape_cin (100 levels)".into(), t));

    // ═══════════════════════════════════════════════════════════════════
    // 3. GRID KINEMATICS
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("GRID KINEMATICS");
    println!("{}", "-".repeat(72));

    for &(nx, ny, iters) in &[(100usize, 100usize, 10_000u64), (250, 250, 2000), (500, 500, 500)] {
        let tag = format!("{}x{}", nx, ny);
        let mut rng = Rng::new(42);
        let u: Vec<f64> = (0..nx * ny).map(|_| rng.randn()).collect();
        let v: Vec<f64> = (0..nx * ny).map(|_| rng.randn()).collect();

        let t = bench(&format!("divergence {}", tag), iters, || {
            black_box(calc::divergence(&u, &v, nx, ny, 10000.0, 10000.0));
        });
        println!("  {:40}  {}", format!("divergence ({})", tag), fmt(t));
        results.push((format!("divergence ({})", tag), t));

        let t = bench(&format!("vorticity {}", tag), iters, || {
            black_box(calc::vorticity(&u, &v, nx, ny, 10000.0, 10000.0));
        });
        println!("  {:40}  {}", format!("vorticity ({})", tag), fmt(t));
        results.push((format!("vorticity ({})", tag), t));
    }

    // ═══════════════════════════════════════════════════════════════════
    // 4. SMOOTHING
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("SMOOTHING");
    println!("{}", "-".repeat(72));

    for &(nx, ny, iters) in &[(100usize, 100usize, 1000u64), (200, 200, 200), (500, 500, 50)] {
        let tag = format!("{}x{}", nx, ny);
        let mut rng = Rng::new(42);
        let data: Vec<f64> = (0..nx * ny).map(|_| rng.randn()).collect();

        let t = bench(&format!("smooth_gaussian {}", tag), iters, || {
            black_box(smooth_gaussian(&data, nx, ny, 5.0));
        });
        println!("  {:40}  {}", format!("smooth_gaussian ({})", tag), fmt(t));
        results.push((format!("smooth_gaussian ({})", tag), t));
    }

    // ═══════════════════════════════════════════════════════════════════
    // 5. INTERPOLATION
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("INTERPOLATION");
    println!("{}", "-".repeat(72));

    for &(n_pts, iters) in &[(100u64, 100_000u64), (1000, 10_000), (10000, 1000)] {
        let tag = format!("{} pts", n_pts);
        let mut rng = Rng::new(42);
        let mut x: Vec<f64> = (0..n_pts).map(|_| rng.next_f64()).collect();
        x.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut xp: Vec<f64> = (0..100).map(|_| rng.next_f64()).collect();
        xp.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let fp: Vec<f64> = (0..100).map(|_| rng.randn()).collect();

        let t = bench(&format!("interpolate_1d {}", tag), iters, || {
            black_box(interpolate_1d(&x, &xp, &fp));
        });
        println!("  {:40}  {}", format!("interpolate_1d ({})", tag), fmt(t));
        results.push((format!("interpolate_1d ({})", tag), t));
    }

    // ═══════════════════════════════════════════════════════════════════
    // 6. WIND CALCULATIONS
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("WIND CALCULATIONS");
    println!("{}", "-".repeat(72));

    for &(n_wind, iters) in &[(100usize, 100_000u64), (10000, 10_000)] {
        let tag = format!("{} pts", n_wind);
        let mut rng = Rng::new(42);
        let u: Vec<f64> = (0..n_wind).map(|_| rng.randn()).collect();
        let v: Vec<f64> = (0..n_wind).map(|_| rng.randn()).collect();

        let t = bench(&format!("wind_speed {}", tag), iters, || {
            black_box(calc::wind_speed(&u, &v));
        });
        println!("  {:40}  {}", format!("wind_speed ({})", tag), fmt(t));
        results.push((format!("wind_speed ({})", tag), t));
    }

    // ═══════════════════════════════════════════════════════════════════
    // 7. COMPOSITE PARAMETERS
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "-".repeat(72));
    println!("COMPOSITE PARAMETERS (scalar)");
    println!("{}", "-".repeat(72));

    let t = bench("STP", 10_000_000, || {
        black_box(calc::significant_tornado_parameter(
            black_box(2000.0), black_box(800.0), black_box(200.0), black_box(25.0),
        ));
    });
    println!("  {:40}  {}", "significant_tornado_parameter", fmt(t));
    results.push(("significant_tornado_parameter".into(), t));

    // ═══════════════════════════════════════════════════════════════════
    // SUMMARY
    // ═══════════════════════════════════════════════════════════════════
    println!();
    println!("{}", "=".repeat(72));
    println!("SUMMARY");
    println!("{}", "=".repeat(72));
    println!("  {:40}  {:>12}", "Benchmark", "Time");
    println!("{}", "-".repeat(72));
    for (name, ms) in &results {
        println!("  {:40}  {:>12}", name, fmt(*ms));
    }
    println!("{}", "=".repeat(72));
}
