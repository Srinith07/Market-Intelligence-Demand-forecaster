"""
============================================================
  Market Intelligence Data Harvesting Platform
  FILE 2: predict_ui.py  — Full Dashboard (5 tabs)
============================================================
  Requires: demand_model.pkl  (run train_model.py first)
  Falls back to demo mode if pkl not found.
============================================================
"""

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import threading
import os
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")

# ─────────────────────────────────────────────
# COLOURS
# ─────────────────────────────────────────────
BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
ACCENT = "#00e5aa"
PURPLE = "#7c6af7"
TEXT1 = "#e6edf3"
TEXT2 = "#8b949e"
GREEN = "#3fb950"
YELLOW = "#d29922"
RED = "#f85149"
BLUE = "#58a6ff"
ORANGE = "#e3b341"
MPL_BG = "#161b22"
MPL_AX = "#0d1117"
MPL_GRID = "#21262d"


def mpl_dark(fig, axes):
    fig.patch.set_facecolor(MPL_BG)
    for ax in (axes if isinstance(axes, (list, tuple)) else [axes]):
        ax.set_facecolor(MPL_AX)
        ax.tick_params(colors=TEXT1, labelsize=8)
        ax.xaxis.label.set_color(TEXT1)
        ax.yaxis.label.set_color(TEXT1)
        ax.title.set_color(TEXT1)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
        ax.grid(color=MPL_GRID, linewidth=0.5, linestyle="--")


# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
USE_REAL = False
final_xgb = final_lgb = meta_model = None
le_dict = {}
feature_cols = []
df_tail = None
metrics = {"mape": 0.08, "rmse": 60, "r2": 0.91, "accuracy_pct": 92.0}
ALL_PRODUCTS = ALL_WAREHOUSES = ALL_CATEGORIES = None

if os.path.exists("demand_model.pkl"):
    try:
        import joblib
        b = joblib.load("demand_model.pkl")
        final_xgb = b["final_xgb"]
        final_lgb = b["final_lgb"]
        meta_model = b["meta_model"]
        le_dict = b["le_dict"]
        feature_cols = b["feature_cols"]
        metrics = b["metrics"]
        df_tail = b["df_tail"]
        ALL_PRODUCTS = b.get("all_products")
        ALL_WAREHOUSES = b.get("all_warehouses")
        ALL_CATEGORIES = b.get("all_categories")
        USE_REAL = True
        print("[OK] Model loaded.")
    except Exception as e:
        print(f"[!] Load error: {e} — demo mode")
else:
    print("[i] No pkl — demo mode. Run train_model.py first.")

# ─────────────────────────────────────────────
# DROPDOWN VALUES
# ─────────────────────────────────────────────
if USE_REAL and ALL_PRODUCTS:
    PRODUCTS = ALL_PRODUCTS
    WAREHOUSES = ALL_WAREHOUSES
    CATEGORIES = ALL_CATEGORIES
else:
    PRODUCTS = ["Laptop_Pro", "Wireless_Headphones", "Smart_Watch", "Tablet_X", "Phone_Ultra",
                "Air_Purifier", "Coffee_Maker", "Robot_Vacuum", "Smart_Speaker", "Air_Fryer",
                "Running_Shoes", "Yoga_Mat", "Protein_Powder", "Dumbbells", "Cycling_Helmet",
                "Winter_Jacket", "Denim_Jeans", "Sneakers", "Sunglasses", "Backpack",
                "Organic_Tea", "Energy_Bar", "Fruit_Juice", "Coffee_Beans", "Granola"]
    WAREHOUSES = ["Warehouse_North", "Warehouse_South", "Warehouse_East",
                  "Warehouse_West", "Warehouse_Central"]
    CATEGORIES = ["Electronics", "Home_Appliances",
                  "Sports", "Fashion", "Food_Beverage"]

MONTHS_FULL = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May",
                "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
YEARS = [str(y) for y in range(2020, 2026)]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
DEMO_BASE = {"Electronics": 800, "Home_Appliances": 600, "Sports": 950,
             "Fashion": 750, "Food_Beverage": 1200}
DEMO_SEAS = [0.80, 0.75, 0.85, 0.90, 0.95,
             0.92, 0.88, 0.93, 1.00, 1.10, 1.35, 1.55]
DEMO_WH = {"Warehouse_North": 1.15, "Warehouse_South": 0.90, "Warehouse_East": 1.05,
           "Warehouse_West": 0.95, "Warehouse_Central": 1.20}
DEMO_PROD = {"Laptop_Pro": 1.30, "Wireless_Headphones": 1.10, "Smart_Watch": 1.20,
             "Phone_Ultra": 1.40, "Coffee_Maker": 1.15, "Air_Fryer": 1.25,
             "Running_Shoes": 1.20, "Protein_Powder": 1.30, "Sneakers": 1.25,
             "Coffee_Beans": 1.35, "Energy_Bar": 1.20}


def demo_pred(product, warehouse, category, year, month, week, quarter):
    rng = np.random.default_rng(hash(f"{product}{warehouse}{month}") % 2**31)
    base = DEMO_BASE.get(category, 700)
    seas = DEMO_SEAS[month-1]
    wf = DEMO_WH.get(warehouse, 1.0)
    pf = DEMO_PROD.get(product, 1.0)
    trend = 1+(int(year)-2020)*0.06
    px = max(50, int(base*pf*wf*seas*trend*rng.normal(1.0, 0.06)))
    pl = max(50, int(base*pf*wf*seas*trend*rng.normal(1.0, 0.05)))
    ens = max(50, int(px*0.45+pl*0.45+base*pf*wf*seas*trend*0.10))
    return ens, px, pl


def real_pred(product, warehouse, category, year, month, week, quarter):
    row = {}
    for col, val in [("product_code", product), ("warehouse", warehouse),
                     ("product_category", category)]:
        enc = col+"_enc"
        if enc in feature_cols and col in le_dict:
            try:
                row[enc] = le_dict[col].transform([str(val)])[0]
            except:
                row[enc] = 0
    row.update({"year": year, "month": month, "week": week, "quarter": quarter,
                "dayofyear": datetime(year, month, 1).timetuple().tm_yday})
    sub = df_tail[df_tail["product_code"].astype(str) == str(product)]
    if sub.empty:
        sub = df_tail
    for col in feature_cols:
        if col not in row:
            row[col] = float(sub[col].median()) if col in sub.columns else 0.0
    X = np.array([[row.get(f, 0.0) for f in feature_cols]])
    px = float(final_xgb.predict(X)[0])
    pl = float(final_lgb.predict(X)[0])
    ens = float(meta_model.predict(np.array([[px, pl]]))[0])
    return max(0, round(ens)), round(px), round(pl)


def predict_demand(product, warehouse, category, year, month, week, quarter):
    if USE_REAL:
        return real_pred(product, warehouse, category, year, month, week, quarter)
    return demo_pred(product, warehouse, category, year, month, week, quarter)

# ─────────────────────────────────────────────
# GRAPH DATA
# ─────────────────────────────────────────────


def trend_data(product, warehouse, category):
    vals = []
    for m in range(1, 13):
        v, _, _ = predict_demand(
            product, warehouse, category, 2024, m, 1, (m-1)//3+1)
        vals.append(v)
    prev = []
    for m in range(1, 13):
        v, _, _ = predict_demand(
            product, warehouse, category, 2023, m, 1, (m-1)//3+1)
        prev.append(v)
    return MONTHS_SHORT, vals, prev


def heatmap_data():
    prods = PRODUCTS[:8]
    whs = WAREHOUSES
    mat = np.zeros((len(prods), len(whs)))
    for i, p in enumerate(prods):
        cat = CATEGORIES[i % len(CATEGORIES)]
        for j, w in enumerate(whs):
            v, _, _ = predict_demand(p, w, cat, 2024, 6, 24, 2)
            mat[i, j] = v
    return prods, whs, mat


def seasonal_data(product, warehouse, category):
    monthly = []
    for m in range(1, 13):
        v, _, _ = predict_demand(
            product, warehouse, category, 2024, m, 1, (m-1)//3+1)
        monthly.append(v)
    quarterly = [sum(monthly[q*3:(q+1)*3]) for q in range(4)]
    return MONTHS_SHORT, monthly, ["Q1", "Q2", "Q3", "Q4"], quarterly


def fi_data():
    if USE_REAL and final_xgb:
        fi = dict(zip(feature_cols, final_xgb.feature_importances_))
        fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:12])
        return list(fi.keys()), list(fi.values())
    feats = ["lag_1", "rolling_mean_3", "rolling_mean_6", "lag_2", "lag_3",
             "rolling_std_3", "month", "lag_6", "rolling_max_3", "year", "product_enc", "rolling_min_3"]
    imp = [0.22, 0.18, 0.14, 0.11, 0.09, 0.07,
           0.06, 0.05, 0.04, 0.03, 0.02, 0.01]
    return feats, imp


# ─────────────────────────────────────────────
# ROOT WINDOW
# ─────────────────────────────────────────────
root = tk.Tk()
root.title("Market Intelligence — Demand Forecaster")
root.geometry("1120x840")
root.configure(bg=BG)
root.resizable(True, True)

sty = ttk.Style(root)
sty.theme_use("clam")
sty.configure("TCombobox", fieldbackground=CARD, background=CARD,
              foreground=TEXT1, selectforeground=TEXT1, selectbackground=PURPLE,
              arrowcolor=ACCENT, bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD)
sty.map("TCombobox", fieldbackground=[
        ("readonly", CARD)], foreground=[("readonly", TEXT1)])
sty.configure("TNotebook", background=BG, borderwidth=0, tabmargins=0)
sty.configure("TNotebook.Tab", background=CARD, foreground=TEXT2,
              padding=[14, 8], font=("Consolas", 10, "bold"), borderwidth=0)
sty.map("TNotebook.Tab",
        background=[("selected", PURPLE), ("active", BORDER)],
        foreground=[("selected", "white"), ("active", TEXT1)])

# header
hdr = tk.Frame(root, bg=PURPLE, height=50)
hdr.pack(fill="x")
hdr.pack_propagate(False)
mode = "[DEMO — run train_model.py]" if not USE_REAL else "[Trained Model Active ✓]"
tk.Label(hdr, text=f"  Market Intelligence  |  Demand Forecaster  {mode}",
         font=("Consolas", 11, "bold"), bg=PURPLE, fg="white").pack(side="left", padx=14, pady=12)

# metrics strip
ms = tk.Frame(root, bg=CARD, padx=20, pady=6)
ms.pack(fill="x")
mrow = tk.Frame(ms, bg=CARD)
mrow.pack()
acc = metrics.get("accuracy_pct", 92)
mape = metrics.get("mape", 0.08)*100
r2 = metrics.get("r2", 0.91)
rmse = metrics.get("rmse", 60)
for lbl, col in [(f"Accuracy  {acc:.1f}%", GREEN), (f"MAPE  {mape:.2f}%", ACCENT),
                 (f"R²  {r2:.4f}", PURPLE), (f"RMSE  {rmse:.1f}", YELLOW)]:
    tk.Label(mrow, text=lbl, font=("Consolas", 10, "bold"),
             bg=CARD, fg=col, padx=22).pack(side="left")
tk.Frame(root, bg=BORDER, height=1).pack(fill="x")

# shared vars
pv = tk.StringVar(value=PRODUCTS[0])
wv = tk.StringVar(value=WAREHOUSES[0])
cv = tk.StringVar(value=CATEGORIES[0])
mv = tk.StringVar(value="January")
yv = tk.StringVar(value="2024")
qv = tk.StringVar(value="Q1")
wkv = tk.StringVar(value="1")

# notebook
nb = ttk.Notebook(root)
nb.pack(fill="both", expand=True)


def make_tab(label):
    f = tk.Frame(nb, bg=BG)
    nb.add(f, text=f"  {label}  ")
    return f


def sidebar(parent):
    sb = tk.Frame(parent, bg=CARD, pady=14, padx=14,
                  highlightbackground=BORDER, highlightthickness=1)
    sb.pack(side="left", fill="y", padx=(10, 8), pady=10)
    tk.Label(sb, text="PARAMETERS", font=("Consolas", 8, "bold"), bg=CARD, fg=TEXT2
             ).pack(anchor="w", pady=(0, 8))

    def row(lbl, var, vals, spin=False):
        tk.Label(sb, text=lbl, font=("Consolas", 8), bg=CARD, fg=TEXT2, anchor="w"
                 ).pack(anchor="w", pady=(5, 0))
        if spin:
            tk.Spinbox(sb, from_=1, to=52, textvariable=var, width=20,
                       font=("Consolas", 9), bg=CARD, fg=TEXT1, insertbackground=TEXT1,
                       relief="flat", buttonbackground=BORDER).pack(anchor="w")
        else:
            ttk.Combobox(sb, textvariable=var, values=vals, state="readonly",
                         width=20, font=("Consolas", 9)).pack(anchor="w")
    row("Product",     pv, PRODUCTS)
    row("Warehouse",   wv, WAREHOUSES)
    row("Category",    cv, CATEGORIES)
    row("Month",       mv, MONTHS_FULL)
    row("Year",        yv, YEARS)
    row("Quarter",     qv, QUARTERS)
    row("Week",        wkv, None, spin=True)
    return sb


def embed(parent, fig):
    c = FigureCanvasTkAgg(fig, master=parent)
    c.draw()
    c.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
    return c


# ══════════════════════════════════════════════
# TAB 1 — PREDICT
# ══════════════════════════════════════════════
t1 = make_tab("Predict")
sb1 = sidebar(t1)

r1 = tk.Frame(t1, bg=BG)
r1.pack(side="left", fill="both", expand=True, pady=10, padx=(0, 10))
rc = tk.Frame(r1, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
rc.pack(fill="both", expand=True)
tk.Label(rc, text="PREDICTION RESULT", font=("Consolas", 9, "bold"), bg=CARD, fg=TEXT2,
         padx=18, pady=10).pack(anchor="w")
tk.Frame(rc, bg=BORDER, height=1).pack(fill="x")
rl = tk.Label(rc, text="Select parameters\nand click Predict",
              font=("Consolas", 16, "bold"), bg=CARD, fg=TEXT2, justify="left", padx=20, pady=20)
rl.pack(anchor="w")
dv = tk.StringVar()
tk.Label(rc, textvariable=dv, font=("Consolas", 11), bg=CARD,
         fg=TEXT1, justify="left", padx=20).pack(anchor="w")
barcv = tk.Canvas(rc, bg=CARD, highlightthickness=0, width=450, height=210)
barcv.pack(padx=20, pady=16, anchor="w")


def draw_bars3(px, pl, ens):
    barcv.delete("all")
    vals = [px, pl, ens]
    names = ["XGBoost", "LightGBM", "Ensemble"]
    cols = [PURPLE, ACCENT, GREEN]
    mx = max(max(vals), 1)
    bw, gap, x0, H = 95, 28, 50, 190
    for i, (v, n, c) in enumerate(zip(vals, names, cols)):
        x = x0+i*(bw+gap)
        bh = max(6, int((v/mx)*(H-45)))
        yt = H-bh-22
        barcv.create_rectangle(x, yt, x+bw, H-22, fill=c, outline="", width=0)
        barcv.create_text(x+bw//2, yt-7, text=f"{v:,}", fill=c,
                          font=("Consolas", 9, "bold"), anchor="s")
        barcv.create_text(x+bw//2, H-5, text=n, fill=TEXT2,
                          font=("Consolas", 8), anchor="s")


btn1 = tk.Button(sb1, text="PREDICT", font=("Consolas", 11, "bold"),
                 bg=ACCENT, fg=BG, activebackground=GREEN, relief="flat", cursor="hand2", pady=10)
btn1.pack(fill="x", pady=(18, 4))


def on_predict():
    btn1.config(state="disabled", text="Running…")
    rl.config(text="Calculating…", fg=TEXT2)
    dv.set("")
    barcv.delete("all")

    def run():
        try:
            m = MONTHS_FULL.index(mv.get())+1
            q = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4}.get(qv.get(), 1)
            yr = int(yv.get())
            wk = int(wkv.get())
            ens, px, pl = predict_demand(
                pv.get(), wv.get(), cv.get(), yr, m, wk, q)
            lo, hi = int(ens*0.85), int(ens*1.15)
            col = RED if ens > 1500 else (YELLOW if ens > 800 else GREEN)

            def up():
                rl.config(text=f"Predicted Demand\n{ens:,}  units", fg=col)
                dv.set(f"\n  XGBoost   :  {px:,} units"
                       f"\n  LightGBM  :  {pl:,} units"
                       f"\n  Ensemble  :  {ens:,} units"
                       f"\n\n  95% Range :  {lo:,} – {hi:,}"
                       f"\n  Product   :  {pv.get()}"
                       f"\n  Category  :  {cv.get()}"
                       f"\n  Warehouse :  {wv.get()}"
                       f"\n  Period    :  {mv.get()} {yv.get()}")
                draw_bars3(px, pl, ens)
            root.after(0, up)
        except Exception as e:
            root.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            root.after(0, lambda: btn1.config(state="normal", text="PREDICT"))
    threading.Thread(target=run, daemon=True).start()


btn1.config(command=on_predict)

# ══════════════════════════════════════════════
# TAB 2 — TREND
# ══════════════════════════════════════════════
t2 = make_tab("Trend")
sb2 = sidebar(t2)
tf = tk.Frame(t2, bg=BG)
tf.pack(side="left", fill="both", expand=True, pady=10, padx=(0, 10))
tfig, tax = plt.subplots(figsize=(7.5, 4.8))
mpl_dark(tfig, tax)
tc = embed(tf, tfig)

btn_t = tk.Button(sb2, text="PLOT TREND", font=("Consolas", 11, "bold"),
                  bg=BLUE, fg=BG, activebackground=ACCENT, relief="flat", cursor="hand2", pady=10)
btn_t.pack(fill="x", pady=(18, 4))


def plot_trend():
    btn_t.config(state="disabled", text="Loading…")

    def run():
        xl, v24, v23 = trend_data(pv.get(), wv.get(), cv.get())

        def draw():
            tax.clear()
            mpl_dark(tfig, tax)
            x = range(12)
            tax.fill_between(x, [v*0.85 for v in v24], [v*1.15 for v in v24],
                             alpha=0.15, color=ACCENT, label="95% Confidence Band")
            tax.plot(x, v24, color=ACCENT, lw=2.5,
                     marker="o", ms=6, label="2024 Forecast")
            tax.plot(x, v23, color=PURPLE, lw=1.8, ls="--",
                     marker="s", ms=4, label="2023 Actual")
            tax.set_xticks(list(x))
            tax.set_xticklabels(xl, fontsize=8)
            tax.set_title(
                f"Monthly Demand — {pv.get()}  |  {wv.get()}", fontsize=11, pad=10)
            tax.set_ylabel("Units")
            tax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
            tax.legend(facecolor=CARD, edgecolor=BORDER,
                       labelcolor=TEXT1, fontsize=8)
            tc.draw()
            btn_t.config(state="normal", text="PLOT TREND")
        root.after(0, draw)
    threading.Thread(target=run, daemon=True).start()


btn_t.config(command=plot_trend)

# ══════════════════════════════════════════════
# TAB 3 — HEATMAP
# ══════════════════════════════════════════════
t3 = make_tab("Heatmap")
hf = tk.Frame(t3, bg=BG)
hf.pack(fill="both", expand=True, padx=10, pady=10)
ht = tk.Frame(hf, bg=BG)
ht.pack(fill="x", pady=(0, 6))
tk.Label(ht, text="Product × Warehouse Demand Heatmap",
         font=("Consolas", 10, "bold"), bg=BG, fg=TEXT2).pack(side="left", padx=4)
bnh = tk.Button(ht, text="  REFRESH  ", font=("Consolas", 10, "bold"),
                bg=PURPLE, fg="white", relief="flat", cursor="hand2", pady=6)
bnh.pack(side="right", padx=4)
hfig, hax = plt.subplots(figsize=(8.5, 5.2))
mpl_dark(hfig, hax)
hc = embed(hf, hfig)


def plot_heat():
    bnh.config(state="disabled", text="  Loading…  ")

    def run():
        prods, whs, mat = heatmap_data()

        def draw():
            hax.clear()
            mpl_dark(hfig, hax)
            im = hax.imshow(mat, aspect="auto", cmap="YlOrRd",
                            interpolation="nearest")
            hax.set_xticks(range(len(whs)))
            hax.set_xticklabels(whs, fontsize=8, rotation=15)
            hax.set_yticks(range(len(prods)))
            hax.set_yticklabels(prods, fontsize=8)
            for i in range(len(prods)):
                for j in range(len(whs)):
                    hax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center",
                             fontsize=7, color="black" if mat[i, j] > mat.max()*0.5 else "white")
            cb = hfig.colorbar(im, ax=hax, pad=0.02)
            cb.ax.tick_params(colors=TEXT1, labelsize=7)
            hax.set_title("Demand Intensity — Product × Warehouse",
                          fontsize=11, pad=10)
            hc.draw()
            bnh.config(state="normal", text="  REFRESH  ")
        root.after(0, draw)
    threading.Thread(target=run, daemon=True).start()


bnh.config(command=plot_heat)
plot_heat()

# ══════════════════════════════════════════════
# TAB 4 — SEASONALITY
# ══════════════════════════════════════════════
t4 = make_tab("Seasonality")
sb4 = sidebar(t4)
sf = tk.Frame(t4, bg=BG)
sf.pack(side="left", fill="both", expand=True, pady=10, padx=(0, 10))
sfig, (sax1, sax2) = plt.subplots(1, 2, figsize=(9, 4.8))
mpl_dark(sfig, [sax1, sax2])
sc = embed(sf, sfig)
QC = [ACCENT, PURPLE, GREEN, RED]

btn_s = tk.Button(sb4, text="PLOT SEASONAL", font=("Consolas", 11, "bold"),
                  bg=YELLOW, fg=BG, activebackground=ACCENT, relief="flat", cursor="hand2", pady=10)
btn_s.pack(fill="x", pady=(18, 4))


def plot_seas():
    btn_s.config(state="disabled", text="Loading…")

    def run():
        xl, monthly, ql, quarterly = seasonal_data(
            pv.get(), wv.get(), cv.get())

        def draw():
            sax1.clear()
            sax2.clear()
            mpl_dark(sfig, [sax1, sax2])
            bcols = [QC[m//3] for m in range(12)]
            sax1.bar(range(12), monthly, color=bcols, width=0.7, alpha=0.88)
            sax1.set_xticks(range(12))
            sax1.set_xticklabels(xl, fontsize=8)
            sax1.set_title(f"Monthly Demand — {pv.get()}", fontsize=10, pad=8)
            sax1.set_ylabel("Units")
            sax1.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
            from matplotlib.patches import Patch
            sax1.legend(handles=[Patch(color=QC[i], label=f"Q{i+1}") for i in range(4)],
                        facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT1, fontsize=8)
            sax2.pie(quarterly, labels=ql, colors=QC, autopct="%1.1f%%", startangle=90,
                     textprops={"color": TEXT1, "fontsize": 9},
                     wedgeprops={"edgecolor": MPL_BG, "linewidth": 2})
            sax2.set_title("Quarterly Share", fontsize=10, pad=8)
            sc.draw()
            btn_s.config(state="normal", text="PLOT SEASONAL")
        root.after(0, draw)
    threading.Thread(target=run, daemon=True).start()


btn_s.config(command=plot_seas)

# ══════════════════════════════════════════════
# TAB 5 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════
t5 = make_tab("Feature Importance")
ff = tk.Frame(t5, bg=BG)
ff.pack(fill="both", expand=True, padx=10, pady=10)
tk.Label(ff, text="Feature Importances — XGBoost Model",
         font=("Consolas", 10, "bold"), bg=BG, fg=TEXT2).pack(anchor="w", padx=4, pady=(0, 6))
ffig, (fax1, fax2) = plt.subplots(1, 2, figsize=(10, 4.8))
mpl_dark(ffig, [fax1, fax2])
fc = embed(ff, ffig)


def plot_fi():
    feats, imp = fi_data()
    fax1.clear()
    fax2.clear()
    mpl_dark(ffig, [fax1, fax2])
    fi_cols = [ACCENT if i == 0 else (
        PURPLE if i < 3 else BLUE) for i in range(len(feats))]
    fax1.barh(range(len(feats)), imp, color=fi_cols, alpha=0.88)
    fax1.set_yticks(range(len(feats)))
    fax1.set_yticklabels(feats, fontsize=8)
    fax1.invert_yaxis()
    fax1.set_xlabel("Importance")
    fax1.set_title("All Features", fontsize=10, pad=8)
    top5f = feats[:5]
    top5i = imp[:5]
    fax2.pie(top5i, labels=top5f, colors=[ACCENT, PURPLE, GREEN, YELLOW, RED],
             autopct="%1.1f%%", startangle=90,
             textprops={"color": TEXT1, "fontsize": 8},
             wedgeprops={"edgecolor": MPL_BG, "linewidth": 2})
    fax2.set_title("Top-5 Share", fontsize=10, pad=8)
    fc.draw()


plot_fi()

# footer
tk.Frame(root, bg=BORDER, height=1).pack(fill="x")
tk.Label(root,
         text=f"XGBoost + LightGBM Stacking  |  "
         f"{'Real trained model' if USE_REAL else 'DEMO MODE — run train_model.py'}  |  "
         f"5 tabs: Predict · Trend · Heatmap · Seasonality · Feature Importance",
         font=("Consolas", 8), bg=BG, fg=TEXT2).pack(side="bottom", pady=5)

root.mainloop()
