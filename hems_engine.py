import time
import numpy as np
import pandas as pd

DEFAULT_CSV_PATH = "dataset_hems_5_rumah_des2026.csv"
PENALTY_WEIGHT = 50000.0


# ==========================================
# 1. MANAJEMEN DATASET & METADATA
# ==========================================
def load_and_prepare_dataset(source):
    """Membaca dataset CSV (path string atau file-like object) dan menyiapkan metadata."""
    df_all = pd.read_csv(source)

    # Fallback aman jika dataset belum memiliki kolom multi-hari
    if "Hari_Ke" not in df_all.columns:
        df_all["Hari_Ke"] = 1
        df_all["Tanggal"] = "2026-12-01"
        df_all["Nama_Hari"] = "Selasa"
        df_all["Tipe_Hari"] = "Weekday"

    house_options = (
        df_all[
            [
                "ID_Rumah",
                "Tipe_Rumah",
                "Golongan_PLN",
                "Batas_MCB_kW",
                "Tarif_Normal_Rp_kWh",
                "Tarif_Peak_Rp_kWh",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    house_label_map = {
        row["ID_Rumah"]: f"{row['ID_Rumah']} — {row['Tipe_Rumah']}"
        for _, row in house_options.iterrows()
    }

    day_options = (
        df_all[["Hari_Ke", "Tanggal", "Nama_Hari", "Tipe_Hari"]]
        .drop_duplicates()
        .sort_values("Hari_Ke")
        .reset_index(drop=True)
    )
    day_label_map = {
        int(row["Hari_Ke"]): f"Hari {int(row['Hari_Ke'])} — {row['Nama_Hari']}, {row['Tanggal']} ({row['Tipe_Hari']})"
        for _, row in day_options.iterrows()
    }

    return df_all, house_options, house_label_map, day_options, day_label_map


def is_in_peak(start_h, dur):
    """Mengecek apakah jadwal perangkat menyentuh jam beban puncak (17.00 - 21.59)."""
    hours = [(start_h + d) % 24 for d in range(dur)]
    return any(17 <= h <= 21 for h in hours)


# ==========================================
# 2. FORMULASI MODEL MATEMATIS HEMS
# ==========================================
def build_problem(df_house_day, p_max, tarif_normal, tarif_peak):
    """Membangun fungsi dekoder jadwal dan fungsi objektif terkendala (biaya + penalti MCB)."""
    tariff = np.full(24, float(tarif_normal))
    tariff[17:22] = float(tarif_peak)  # Peak Hours: 17.00 - 21.59

    active_df = df_house_day[df_house_day["Aktif"] == True].copy()
    fixed_df = active_df[active_df["Kategori"] == "Fixed"]
    shift_df = active_df[active_df["Kategori"] == "Shiftable"].reset_index(drop=True)

    p_fixed = np.zeros(24)
    for _, row in fixed_df.iterrows():
        p_kw = float(row["Daya_Watt"]) / 1000.0
        start = int(row["Jam_Aktual"])
        dur = int(row["Durasi_Jam"])
        end = start + dur
        if end <= 24:
            p_fixed[start:end] += p_kw
        else:
            p_fixed[start:24] += p_kw
            p_fixed[0 : end - 24] += p_kw

    dim = len(shift_df)
    lb = shift_df["Jam_Awal_Min"].to_numpy(dtype=float) if dim > 0 else np.array([])
    ub = shift_df["Jam_Akhir_Max"].to_numpy(dtype=float) if dim > 0 else np.array([])
    p_kws = (shift_df["Daya_Watt"].to_numpy(dtype=float) / 1000.0) if dim > 0 else np.array([])
    durs = shift_df["Durasi_Jam"].to_numpy(dtype=int) if dim > 0 else np.array([])

    def decode_schedule(start_hours):
        total_power = p_fixed.copy()
        starts = np.rint(start_hours).astype(int)
        for i in range(dim):
            s = starts[i]
            d = durs[i]
            pk = p_kws[i]
            end = s + d
            if end <= 24:
                total_power[s:end] += pk
            else:
                total_power[s:24] += pk
                total_power[0 : end - 24] += pk
        return total_power

    def objective_function(start_hours):
        total_power = decode_schedule(start_hours)
        cost = float(np.dot(total_power, tariff))
        overload = np.maximum(0.0, total_power - p_max)
        penalty = PENALTY_WEIGHT * float(np.sum(overload))
        return cost + penalty

    return shift_df, tariff, dim, lb, ub, decode_schedule, objective_function


# ==========================================
# 3. ALGORITMA METAHEURISTIK (PSO, GWO, HYBRID)
# ==========================================
def run_pso(obj_func, lb, ub, pop, iters, w=0.7, c1=1.5, c2=1.5):
    """Metode 1 (Konvensional): Particle Swarm Optimization (PSO)."""
    dim = len(lb)
    X = np.random.uniform(lb, ub, (pop, dim))
    V = np.zeros((pop, dim))
    pbest = X.copy()
    pbest_fit = np.array([obj_func(ind) for ind in X])
    g_idx = int(np.argmin(pbest_fit))
    gbest, gbest_fit = pbest[g_idx].copy(), float(pbest_fit[g_idx])
    curve = np.empty(iters)

    for t in range(iters):
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X = np.clip(X + V, lb, ub)
        for i in range(pop):
            fit = obj_func(X[i])
            if fit < pbest_fit[i]:
                pbest[i], pbest_fit[i] = X[i].copy(), fit
                if fit < gbest_fit:
                    gbest, gbest_fit = X[i].copy(), fit
        curve[t] = gbest_fit

    return gbest, gbest_fit, curve


def run_gwo(obj_func, lb, ub, pop, iters):
    """Metode 2 (Konvensional): Grey Wolf Optimizer (GWO)."""
    dim = len(lb)
    X = np.random.uniform(lb, ub, (pop, dim))
    a_pos, b_pos, d_pos = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    a_sc, b_sc, d_sc = np.inf, np.inf, np.inf
    curve = np.empty(iters)

    for t in range(iters):
        for i in range(pop):
            fit = obj_func(X[i])
            if fit < a_sc:
                d_sc, d_pos = b_sc, b_pos.copy()
                b_sc, b_pos = a_sc, a_pos.copy()
                a_sc, a_pos = fit, X[i].copy()
            elif fit < b_sc:
                d_sc, d_pos = b_sc, b_pos.copy()
                b_sc, b_pos = fit, X[i].copy()
            elif fit < d_sc:
                d_sc, d_pos = fit, X[i].copy()

        a = 2.0 - t * (2.0 / iters)
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X1 = a_pos - (2 * a * r1 - a) * np.abs(2 * r2 * a_pos - X)
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X2 = b_pos - (2 * a * r1 - a) * np.abs(2 * r2 * b_pos - X)
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X3 = d_pos - (2 * a * r1 - a) * np.abs(2 * r2 * d_pos - X)
        X = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
        curve[t] = a_sc

    return a_pos, a_sc, curve


def run_hybrid_psogwo(obj_func, lb, ub, pop, iters):
    """Metode 3 (Proposed Method): Hybrid PSO-GWO dengan bobot inersia adaptif."""
    dim = len(lb)
    X = np.random.uniform(lb, ub, (pop, dim))
    V = np.zeros((pop, dim))
    a_pos, b_pos, d_pos = np.zeros(dim), np.zeros(dim), np.zeros(dim)
    a_sc, b_sc, d_sc = np.inf, np.inf, np.inf
    curve = np.empty(iters)

    for t in range(iters):
        for i in range(pop):
            fit = obj_func(X[i])
            if fit < a_sc:
                d_sc, d_pos = b_sc, b_pos.copy()
                b_sc, b_pos = a_sc, a_pos.copy()
                a_sc, a_pos = fit, X[i].copy()
            elif fit < b_sc:
                d_sc, d_pos = b_sc, b_pos.copy()
                b_sc, b_pos = fit, X[i].copy()
            elif fit < d_sc:
                d_sc, d_pos = fit, X[i].copy()

        a = 2.0 - t * (2.0 / iters)
        w = 0.5 + np.random.rand() / 2.0
        c1 = c2 = c3 = 0.5

        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X1 = a_pos - (2 * a * r1 - a) * np.abs(2 * r2 * a_pos - X)
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X2 = b_pos - (2 * a * r1 - a) * np.abs(2 * r2 * b_pos - X)
        r1, r2 = np.random.rand(pop, dim), np.random.rand(pop, dim)
        X3 = d_pos - (2 * a * r1 - a) * np.abs(2 * r2 * d_pos - X)

        r1, r2, r3 = np.random.rand(pop, dim), np.random.rand(pop, dim), np.random.rand(pop, dim)
        V = w * (V + c1 * r1 * (X1 - X) + c2 * r2 * (X2 - X) + c3 * r3 * (X3 - X))
        X = np.clip(X + V, lb, ub)
        curve[t] = a_sc

    return a_pos, a_sc, curve


# ==========================================
# 4. SERVICE RUNNERS (HARIAN, BATCH, TUNING)
# ==========================================
def run_daily_simulation(
    df_devices,
    p_max,
    tarif_normal,
    tarif_peak,
    algos_to_run,
    pop_size,
    max_iter,
    n_runs,
    w_pso=0.7,
    c1_pso=1.5,
    c2_pso=1.5,
):
    """Menjalankan simulasi optimasi harian untuk 1 rumah & 1 hari."""
    shift_df, tariff, dim, lb, ub, decode_schedule, objective_function = build_problem(
        df_devices, p_max, tarif_normal, tarif_peak
    )

    if dim == 0:
        return {"error": "Minimal aktifkan 1 perangkat kategori 'Shiftable' agar optimasi dapat dijalankan."}

    baseline_starts = shift_df["Jam_Aktual"].to_numpy(dtype=float)
    baseline_power = decode_schedule(baseline_starts)
    baseline_raw_cost = float(np.dot(baseline_power, tariff))
    baseline_max_kw = float(np.max(baseline_power))
    baseline_trip = baseline_max_kw > p_max + 1e-9

    summary_rows = [
        {
            "Metode": "Baseline (Kebiasaan Awal)",
            "Best Cost (Rp)": round(baseline_raw_cost, 2),
            "Mean Cost (Rp)": round(baseline_raw_cost, 2),
            "Worst Cost (Rp)": round(baseline_raw_cost, 2),
            "Std. Deviasi": 0.0,
            "Max Load (kW)": round(baseline_max_kw, 3),
            "Status MCB": "⚠️ TRIP (OVERLOAD)" if baseline_trip else "✅ AMAN",
            "Konvergen": "-",
        }
    ]

    all_curves = {}
    best_solutions = {}

    for name in algos_to_run:
        fits, runs_curves = [], []
        best_sol, best_val = None, np.inf
        for _ in range(n_runs):
            if name == "PSO":
                sol, val, c = run_pso(objective_function, lb, ub, pop_size, max_iter, w_pso, c1_pso, c2_pso)
            elif name == "GWO":
                sol, val, c = run_gwo(objective_function, lb, ub, pop_size, max_iter)
            else:
                sol, val, c = run_hybrid_psogwo(objective_function, lb, ub, pop_size, max_iter)
            fits.append(val)
            runs_curves.append(c)
            if val < best_val:
                best_val, best_sol = val, sol

        mean_c = np.mean(runs_curves, axis=0)
        conv_iter = int(np.where(mean_c <= np.min(mean_c) * 1.001)[0][0] + 1)
        opt_p = decode_schedule(best_sol)
        opt_raw_cost = float(np.dot(opt_p, tariff))
        opt_max_kw = float(np.max(opt_p))

        all_curves[name] = mean_c
        best_solutions[name] = best_sol

        summary_rows.append(
            {
                "Metode": name,
                "Best Cost (Rp)": round(opt_raw_cost, 2),
                "Mean Cost (Rp)": round(float(np.mean(fits)), 2),
                "Worst Cost (Rp)": round(float(np.max(fits)), 2),
                "Std. Deviasi": round(float(np.std(fits)), 2),
                "Max Load (kW)": round(opt_max_kw, 3),
                "Status MCB": "✅ AMAN" if opt_max_kw <= p_max + 1e-9 else "⚠️ OVERLOAD",
                "Konvergen": f"Iterasi ke-{conv_iter}",
            }
        )

    best_algo_name = "Hybrid PSO-GWO" if "Hybrid PSO-GWO" in best_solutions else algos_to_run[0]
    best_opt_power = decode_schedule(best_solutions[best_algo_name])
    best_opt_cost = float(np.dot(best_opt_power, tariff))
    best_opt_max = float(np.max(best_opt_power))
    hemat_rp = baseline_raw_cost - best_opt_cost
    hemat_pct = (hemat_rp / baseline_raw_cost) * 100
    opt_safe = best_opt_max <= p_max + 1e-9

    # Tabel Rekomendasi Jadwal
    sched_rows = []
    sol_vec = best_solutions[best_algo_name]
    for i in range(dim):
        s_old = int(shift_df.loc[i, "Jam_Aktual"])
        dur = int(shift_df.loc[i, "Durasi_Jam"])
        s_new = int(np.round(sol_vec[i]))
        old_peak = is_in_peak(s_old, dur)
        new_peak = is_in_peak(s_new, dur)

        if s_old == s_new:
            ket = "✅ Tetap (sudah optimal)"
        elif old_peak and not new_peak:
            ket = "💰 Digeser keluar jam tarif mahal"
        elif not old_peak and not new_peak:
            ket = "🛡️ Digeser agar beban merata / aman MCB"
        else:
            ket = "🔄 Penyesuaian jadwal optimal"

        sched_rows.append(
            {
                "Perangkat": shift_df.loc[i, "Perangkat"],
                "Daya (W)": int(shift_df.loc[i, "Daya_Watt"]),
                "Durasi": f"{dur} jam",
                "Jadwal Awal (Baseline)": f"{s_old:02d}:00 – {(s_old + dur) % 24:02d}:00",
                f"Jadwal Rekomendasi ({best_algo_name})": f"{s_new:02d}:00 – {(s_new + dur) % 24:02d}:00",
                "Keterangan": ket,
            }
        )

    return {
        "error": None,
        "best_algo_name": best_algo_name,
        "baseline_power": baseline_power,
        "baseline_raw_cost": baseline_raw_cost,
        "baseline_max_kw": baseline_max_kw,
        "baseline_trip": baseline_trip,
        "best_opt_power": best_opt_power,
        "best_opt_cost": best_opt_cost,
        "best_opt_max": best_opt_max,
        "opt_safe": opt_safe,
        "hemat_rp": hemat_rp,
        "hemat_pct": hemat_pct,
        "all_curves": all_curves,
        "df_summary": pd.DataFrame(summary_rows),
        "df_schedule": pd.DataFrame(sched_rows),
    }


def run_batch_simulation(
    df_all,
    house_options,
    day_options,
    pop_size,
    max_iter,
    n_runs,
    w_pso=0.7,
    c1_pso=1.5,
    c2_pso=1.5,
    progress_callback=None,
):
    """Menjalankan pengujian serentak seluruh rumah x seluruh hari untuk Tabel 3 Paper."""
    n_houses_total = len(house_options)
    n_days_total = len(day_options)
    total_tasks = n_houses_total * n_days_total
    done_tasks = 0

    summary_nd_rows = []
    detail_daily_rows = []

    total_base_all_houses = 0.0
    total_hybrid_all_houses = 0.0
    total_trip_prevented = 0

    for _, h_meta in house_options.iterrows():
        hid = h_meta["ID_Rumah"]
        p_max_h = float(h_meta["Batas_MCB_kW"])
        t_norm_h = float(h_meta["Tarif_Normal_Rp_kWh"])
        t_peak_h = float(h_meta["Tarif_Peak_Rp_kWh"])

        base_total_cost = 0.0
        base_max_kw_all = 0.0
        base_trip_days = 0

        algo_run_totals = {a: np.zeros(n_runs) for a in ["PSO", "GWO", "Hybrid PSO-GWO"]}
        algo_best_cost_sum = {a: 0.0 for a in ["PSO", "GWO", "Hybrid PSO-GWO"]}
        algo_max_kw_all = {a: 0.0 for a in ["PSO", "GWO", "Hybrid PSO-GWO"]}
        algo_conv_iters = {a: [] for a in ["PSO", "GWO", "Hybrid PSO-GWO"]}

        for _, d_meta in day_options.iterrows():
            day_num = int(d_meta["Hari_Ke"])
            if progress_callback is not None:
                progress_callback(
                    done_tasks / total_tasks,
                    f"⏳ Memproses {hid} ({h_meta['Golongan_PLN']}) — Hari {day_num}/{n_days_total}...",
                )

            df_hd = df_all[(df_all["ID_Rumah"] == hid) & (df_all["Hari_Ke"] == day_num)].reset_index(drop=True)
            shift_h, tariff_h, dim_h, lb_h, ub_h, decode_h, obj_h = build_problem(
                df_hd, p_max_h, t_norm_h, t_peak_h
            )

            base_p = decode_h(shift_h["Jam_Aktual"].to_numpy(dtype=float))
            base_c = float(np.dot(base_p, tariff_h))
            base_mx = float(np.max(base_p))

            base_total_cost += base_c
            base_max_kw_all = max(base_max_kw_all, base_mx)
            if base_mx > p_max_h + 1e-9:
                base_trip_days += 1

            day_row = {
                "ID_Rumah": hid,
                "Hari_Ke": day_num,
                "Tanggal": d_meta["Tanggal"],
                "Tipe_Hari": d_meta["Tipe_Hari"],
                "Baseline_Rp": round(base_c, 2),
                "Baseline_Max_kW": round(base_mx, 3),
            }

            for algo in ["PSO", "GWO", "Hybrid PSO-GWO"]:
                fits, curves = [], []
                best_sol, best_val = None, np.inf
                for r in range(n_runs):
                    if algo == "PSO":
                        sol, val, c = run_pso(obj_h, lb_h, ub_h, pop_size, max_iter, w_pso, c1_pso, c2_pso)
                    elif algo == "GWO":
                        sol, val, c = run_gwo(obj_h, lb_h, ub_h, pop_size, max_iter)
                    else:
                        sol, val, c = run_hybrid_psogwo(obj_h, lb_h, ub_h, pop_size, max_iter)
                    fits.append(val)
                    curves.append(c)
                    algo_run_totals[algo][r] += val
                    if val < best_val:
                        best_val, best_sol = val, sol

                mean_c = np.mean(curves, axis=0)
                conv_it = int(np.where(mean_c <= np.min(mean_c) * 1.001)[0][0] + 1)
                opt_p = decode_h(best_sol)
                opt_c = float(np.dot(opt_p, tariff_h))
                opt_mx = float(np.max(opt_p))

                algo_best_cost_sum[algo] += opt_c
                algo_max_kw_all[algo] = max(algo_max_kw_all[algo], opt_mx)
                algo_conv_iters[algo].append(conv_it)

                day_row[f"{algo}_Best_Rp"] = round(opt_c, 2)
                day_row[f"{algo}_Max_kW"] = round(opt_mx, 3)

            detail_daily_rows.append(day_row)
            done_tasks += 1
            if progress_callback is not None:
                progress_callback(done_tasks / total_tasks, None)

        total_base_all_houses += base_total_cost
        total_hybrid_all_houses += algo_best_cost_sum["Hybrid PSO-GWO"]
        if algo_max_kw_all["Hybrid PSO-GWO"] <= p_max_h + 1e-9:
            total_trip_prevented += base_trip_days

        col_best = f"Best Total {n_days_total}H (Rp)"
        col_mean = f"Mean Total {n_days_total}H (Rp)"
        col_worst = f"Worst Total {n_days_total}H (Rp)"
        col_hemat = f"Hemat {n_days_total}H (%)"

        summary_nd_rows.append(
            {
                "ID_Rumah": hid,
                "Golongan_PLN": h_meta["Golongan_PLN"],
                "MCB (kW)": p_max_h,
                "Metode": "Baseline",
                col_best: round(base_total_cost, 2),
                col_mean: round(base_total_cost, 2),
                col_worst: round(base_total_cost, 2),
                "Std. Deviasi": 0.0,
                col_hemat: 0.0,
                "Max Load (kW)": round(base_max_kw_all, 3),
                "Status MCB": "✅ AMAN" if base_trip_days == 0 else f"⚠️ TRIP ({base_trip_days}/{n_days_total} hr)",
                "Rata2 Konvergen": "-",
            }
        )

        for algo in ["PSO", "GWO", "Hybrid PSO-GWO"]:
            totals = algo_run_totals[algo]
            best_nd = algo_best_cost_sum[algo]
            hemat_pct = ((base_total_cost - best_nd) / base_total_cost) * 100
            mx_kw = algo_max_kw_all[algo]
            summary_nd_rows.append(
                {
                    "ID_Rumah": hid,
                    "Golongan_PLN": h_meta["Golongan_PLN"],
                    "MCB (kW)": p_max_h,
                    "Metode": algo,
                    col_best: round(best_nd, 2),
                    col_mean: round(float(np.mean(totals)), 2),
                    col_worst: round(float(np.max(totals)), 2),
                    "Std. Deviasi": round(float(np.std(totals)), 2),
                    col_hemat: round(hemat_pct, 2),
                    "Max Load (kW)": round(mx_kw, 3),
                    "Status MCB": "✅ AMAN" if mx_kw <= p_max_h + 1e-9 else "⚠️ OVERLOAD",
                    "Rata2 Konvergen": f"Iterasi ke-{np.mean(algo_conv_iters[algo]):.1f}",
                }
            )

    total_saved_rp = total_base_all_houses - total_hybrid_all_houses
    total_saved_pct = (total_saved_rp / total_base_all_houses) * 100 if total_base_all_houses > 0 else 0.0

    return {
        "df_summary": pd.DataFrame(summary_nd_rows),
        "df_detail": pd.DataFrame(detail_daily_rows),
        "total_base_all_houses": total_base_all_houses,
        "total_hybrid_all_houses": total_hybrid_all_houses,
        "total_saved_rp": total_saved_rp,
        "total_saved_pct": total_saved_pct,
        "total_trip_prevented": total_trip_prevented,
    }


def run_parameter_tuning(
    df_house_day,
    p_max,
    tarif_normal,
    tarif_peak,
    max_iter=100,
    tune_runs=5,
    progress_callback=None,
):
    """
    Menjalankan eksperimen manual parameter tuning (14 kombinasi) sesuai syarat Case Study 1:
    - PSO: variasi inertia weight (w), cognitive/social (c1, c2), populasi (N), & iterasi (T_max)
    - GWO: variasi jumlah serigala (N = 20, 30, 40) & jumlah iterasi (T_max = 50, 100, 150)
    - Hybrid PSO-GWO: variasi populasi (N = 20, 30, 40) & jumlah iterasi (T_max = 50, 100, 150)
    """
    _, _, _, lb_t, ub_t, _, obj_t = build_problem(df_house_day, p_max, tarif_normal, tarif_peak)

    configs = [
        # PSO: variasi w, c1, c2, N, dan T_max
        ("PSO", {"pop": 20, "iters": 50, "w": 0.4, "c1": 1.0, "c2": 1.0}),
        ("PSO", {"pop": 30, "iters": 100, "w": 0.7, "c1": 1.5, "c2": 1.5}),
        ("PSO", {"pop": 40, "iters": 100, "w": 0.9, "c1": 2.0, "c2": 2.0}),
        ("PSO", {"pop": 30, "iters": 150, "w": 0.7, "c1": 1.5, "c2": 1.5}),
        # GWO: variasi jumlah serigala (N) dan iterasi (T_max)
        ("GWO", {"pop": 20, "iters": 50}),
        ("GWO", {"pop": 20, "iters": 100}),
        ("GWO", {"pop": 30, "iters": 100}),
        ("GWO", {"pop": 40, "iters": 100}),
        ("GWO", {"pop": 30, "iters": 150}),
        # Hybrid PSO-GWO: variasi populasi (N) dan iterasi (T_max)
        ("Hybrid PSO-GWO", {"pop": 20, "iters": 50}),
        ("Hybrid PSO-GWO", {"pop": 20, "iters": 100}),
        ("Hybrid PSO-GWO", {"pop": 30, "iters": 100}),
        ("Hybrid PSO-GWO", {"pop": 40, "iters": 100}),
        ("Hybrid PSO-GWO", {"pop": 30, "iters": 150}),
    ]

    total_cfg = len(configs)
    tune_rows = []

    for idx, (algo, cfg) in enumerate(configs):
        if progress_callback is not None:
            progress_callback(idx / total_cfg, f"⏳ Tuning {algo} ({idx + 1}/{total_cfg})...")

        fits = []
        conv_iters = []
        t0 = time.perf_counter()

        for _ in range(tune_runs):
            if algo == "PSO":
                _, val, curve = run_pso(
                    obj_t, lb_t, ub_t, cfg["pop"], cfg["iters"], cfg["w"], cfg["c1"], cfg["c2"]
                )
                param_str = f"N={cfg['pop']}, T_max={cfg['iters']}, w={cfg['w']}, c1={cfg['c1']}, c2={cfg['c2']}"
            elif algo == "GWO":
                _, val, curve = run_gwo(obj_t, lb_t, ub_t, cfg["pop"], cfg["iters"])
                param_str = f"N={cfg['pop']}, T_max={cfg['iters']}, a: 2→0"
            else:
                _, val, curve = run_hybrid_psogwo(obj_t, lb_t, ub_t, cfg["pop"], cfg["iters"])
                param_str = f"N={cfg['pop']}, T_max={cfg['iters']}, w=adaptif, c1=c2=c3=0.5"

            fits.append(val)
            conv_it = int(np.where(curve <= np.min(curve) * 1.001)[0][0] + 1)
            conv_iters.append(conv_it)

        elapsed_ms = ((time.perf_counter() - t0) / tune_runs) * 1000.0

        tune_rows.append(
            {
                "Algoritma": algo,
                "Populasi (N)": cfg["pop"],
                "Iterasi (T_max)": cfg["iters"],
                "Kombinasi Parameter": param_str,
                "Best Fitness (Rp)": round(float(np.min(fits)), 2),
                "Mean Fitness (Rp)": round(float(np.mean(fits)), 2),
                "Worst Fitness (Rp)": round(float(np.max(fits)), 2),
                "Std. Deviasi": round(float(np.std(fits)), 2),
                "Rata2 Konvergen": f"Iterasi ke-{np.mean(conv_iters):.1f}",
                "Waktu/Run (ms)": round(elapsed_ms, 1),
            }
        )

    if progress_callback is not None:
        progress_callback(1.0, "✅ Eksperimen Parameter Tuning selesai!")

    return pd.DataFrame(tune_rows)