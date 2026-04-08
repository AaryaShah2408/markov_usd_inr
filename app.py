"""
============================================================
  Markov Modeling of Currency Exchange Rates (USD/INR)
  Data Source: Reserve Bank of India (RBI)
  Dataset   : Daily Interbank Forex Rates (Aug 2000 - Feb 2026)
============================================================
"""

# ----------------------------------------------------------------
# 0.  IMPORTS
# ----------------------------------------------------------------
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.linalg import eig
import os

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------------
# HELPER: ADF unit-root test (no statsmodels required)
# ----------------------------------------------------------------
def adf_test(series, max_lag=5):
    """
    Augmented Dickey-Fuller test via OLS regression.
    H0: series has a unit root (non-stationary).
    Returns: (adf_stat, p_value, lag_used, critical_values_dict)
    """
    y = np.asarray(series.dropna(), dtype=float)
    n = len(y)
    best_aic, best_lag = np.inf, 1

    for lag in range(1, max_lag + 1):
        dy = np.diff(y)
        nr = n - lag - 1
        if nr <= lag + 2:
            continue
        Xl = np.column_stack([dy[lag-k-1: lag-k-1+nr] for k in range(lag)])
        X  = np.column_stack([Xl, y[lag: lag+nr], np.ones(nr)])
        dyt = dy[lag: lag+nr]
        if X.shape[0] <= X.shape[1]:
            continue
        b, *_ = np.linalg.lstsq(X, dyt, rcond=None)
        sse = ((dyt - X @ b)**2).sum()
        aic = n * np.log(sse / n) + 2 * X.shape[1]
        if aic < best_aic:
            best_aic, best_lag = aic, lag

    lag = best_lag
    dy = np.diff(y)
    nr = n - lag - 1
    Xl = np.column_stack([dy[lag-k-1: lag-k-1+nr] for k in range(lag)])
    X  = np.column_stack([Xl, y[lag: lag+nr], np.ones(nr)])
    dyt = dy[lag: lag+nr]
    b, *_ = np.linalg.lstsq(X, dyt, rcond=None)
    resid = dyt - X @ b
    var_e = (resid**2).sum() / (len(dyt) - X.shape[1])
    se    = np.sqrt(np.diag(np.linalg.pinv(X.T @ X) * var_e))
    adf_s = b[-2] / se[-2]          # coefficient on y_{t-1}

    cv = {"1%": -3.43, "5%": -2.86, "10%": -2.57}
    tau = adf_s
    if   tau < cv["1%"]:  p = 0.005
    elif tau < cv["5%"]:  p = 0.01  + (tau-cv["1%"])/(cv["5%"]-cv["1%"])  * 0.04
    elif tau < cv["10%"]: p = 0.05  + (tau-cv["5%"])/(cv["10%"]-cv["5%"]) * 0.05
    elif tau < -1.94:     p = 0.10  + (tau-cv["10%"])/(-1.94-cv["10%"])   * 0.15
    else:                 p = min(0.99, 0.25 + (tau+1.94)/3.0 * 0.74)

    return adf_s, p, lag, cv


# ================================================================
# 1.  DATA LOADING AND PREPROCESSING
# ================================================================
print("="*62)
print("  STEP 1: Data Loading & Preprocessing")
print("="*62)

raw = pd.read_excel(
    r"C:\Users\Hp\Desktop\stpa project\Daily Interbank Forex Rates (USD vis-a-vis INR).xlsx",
    sheet_name="Forex Rates", header=None
)
# Row index 9 holds the true column headers; data begins at row 10
raw.columns = raw.iloc[9]
df = raw.iloc[10:][["Date", "RBI Reference Rate"]].copy()
df.columns = ["Date", "Rate"]
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Rate"] = pd.to_numeric(df["Rate"], errors="coerce")
# Remove holiday artefacts (RBI records 0.00 on some bank holidays)
df = df[(df["Rate"].notna()) & (df["Rate"] > 0)]
df = df.sort_values("Date").reset_index(drop=True)

df["Daily_Change"] = df["Rate"].diff()
df["Pct_Change"]   = df["Rate"].pct_change() * 100
df = df.dropna().reset_index(drop=True)

print(f"  Observations loaded : {len(df):,} trading days")
print(f"  Date range          : {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"  Rate range          : Rs.{df['Rate'].min():.4f} - Rs.{df['Rate'].max():.4f}")
print()
print(df[["Date","Rate","Daily_Change","Pct_Change"]].head(8).to_string(index=False))
print()


# ================================================================
# 2.  STATIONARITY ANALYSIS
# ================================================================
print("="*62)
print("  STEP 2: Stationarity Analysis")
print("="*62)

adf_l, p_l, lag_l, cv_l = adf_test(df["Rate"])
conc_l = "NON-STATIONARY (unit root)" if p_l > 0.05 else "STATIONARY"
print(f"\n  [A] ADF Test on Price Levels")
print(f"      ADF stat  : {adf_l:.4f}")
print(f"      p-value   : {p_l:.4f}")
print(f"      Lag used  : {lag_l}")
print(f"      Crit vals : 1%={cv_l['1%']}  5%={cv_l['5%']}  10%={cv_l['10%']}")
print(f"      Result    : {conc_l}")

adf_r, p_r, lag_r, cv_r = adf_test(df["Pct_Change"])
conc_r = "STATIONARY" if p_r < 0.05 else "NON-STATIONARY"
print(f"\n  [B] ADF Test on Daily % Returns")
print(f"      ADF stat  : {adf_r:.4f}")
print(f"      p-value   : {p_r:.4f}")
print(f"      Lag used  : {lag_r}")
print(f"      Crit vals : 1%={cv_r['1%']}  5%={cv_r['5%']}  10%={cv_r['10%']}")
print(f"      Result    : {conc_r}")
print()

# Figure 1
fig = plt.figure(figsize=(14, 10))
fig.suptitle("USD/INR Exchange Rate  -  Stationarity Analysis  (Source: RBI)",
             fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

ax0 = fig.add_subplot(gs[0, :])
ax0.plot(df["Date"], df["Rate"], color="#1565C0", lw=0.7, alpha=0.9)
ax0.fill_between(df["Date"], df["Rate"], df["Rate"].min(), alpha=0.08, color="#1565C0")
ax0.set_title(f"(A) Price Levels  [ADF p={p_l:.4f} -> {conc_l}]",
              fontweight="bold", fontsize=9)
ax0.set_xlabel("Date"); ax0.set_ylabel("INR per USD"); ax0.grid(True, alpha=0.3)

ax1 = fig.add_subplot(gs[1, 0])
ax1.plot(df["Date"], df["Pct_Change"], color="#E53935", lw=0.5, alpha=0.75)
ax1.axhline(0, color="black", lw=0.8, ls="--")
ax1.set_title(f"(B) Daily % Returns  [ADF p={p_r:.4f} -> {conc_r}]",
              fontweight="bold", fontsize=9)
ax1.set_xlabel("Date"); ax1.set_ylabel("% Change"); ax1.grid(True, alpha=0.3)

max_lags_acf = 30
acf_vals = [df["Pct_Change"].autocorr(lag=k) for k in range(1, max_lags_acf+1)]
conf = 1.96 / np.sqrt(len(df))
ax2 = fig.add_subplot(gs[1, 1])
ax2.bar(range(1, max_lags_acf+1), acf_vals, color="#43A047", width=0.65)
ax2.axhline( conf, color="red", ls="--", lw=1.2, label="95% CI")
ax2.axhline(-conf, color="red", ls="--", lw=1.2)
ax2.axhline(0, color="black", lw=0.7)
ax2.set_title("(C) ACF of Daily Returns", fontweight="bold", fontsize=9)
ax2.set_xlabel("Lag"); ax2.set_ylabel("Autocorrelation")
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

plt.savefig(f"{OUTPUT_DIR}/fig1_stationarity.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 1 saved: fig1_stationarity.png")


# ================================================================
# 3.  STATE CONVERSION
# ================================================================
print("="*62)
print("  STEP 3: State Conversion")
print("="*62)

THRESHOLD = 0.10  # percent; defines the Stable zone

def classify(pct):
    if   pct >  THRESHOLD: return "Increase"
    elif pct < -THRESHOLD: return "Decrease"
    else:                   return "Stable"

df["State"] = df["Pct_Change"].apply(classify)
state_counts = df["State"].value_counts()

print(f"\n  Threshold: +/-{THRESHOLD}%  defines the Stable state")
print("\n  State frequencies:")
for s, c in state_counts.items():
    print(f"    {s:<10}: {c:5d}  ({c/len(df)*100:.1f}%)")
print()

STATE_COLORS = {"Increase": "#2E7D32", "Decrease": "#C62828", "Stable": "#F57C00"}

# Figure 2 - return distribution + pie
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Return Distribution and State Proportions", fontweight="bold")

pct_clip = df["Pct_Change"].clip(-3, 3)
axes[0].hist(pct_clip, bins=100, color="#1565C0", alpha=0.7, edgecolor="white", lw=0.2)
axes[0].axvline( THRESHOLD, color="#C62828", ls="--", lw=1.8, label=f"+{THRESHOLD}%")
axes[0].axvline(-THRESHOLD, color="#2E7D32", ls="--", lw=1.8, label=f"-{THRESHOLD}%")
axes[0].set_xlabel("Daily % Change (clipped -3% to +3%)")
axes[0].set_ylabel("Frequency")
axes[0].set_title("(A) Return Distribution with State Thresholds", fontweight="bold")
axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

labels = [f"{s}\n{state_counts.get(s,0)/len(df)*100:.1f}%" for s in state_counts.index]
axes[1].pie(
    state_counts.values, labels=labels,
    colors=[STATE_COLORS[s] for s in state_counts.index],
    autopct="%1.1f%%", startangle=140,
    wedgeprops=dict(edgecolor="white", lw=1.5)
)
axes[1].set_title("(B) State Proportions", fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_state_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 2 saved: fig2_state_dist.png")

# Figure 3 - state sequence
fig, axes = plt.subplots(2, 1, figsize=(14, 6), gridspec_kw={"height_ratios":[3,1]})
fig.suptitle("USD/INR Rate and Markov State Sequence", fontweight="bold")

axes[0].plot(df["Date"], df["Rate"], color="#1565C0", lw=0.7)
axes[0].set_ylabel("INR per USD"); axes[0].set_title("(A) Exchange Rate"); axes[0].grid(True, alpha=0.3)

for s, c in STATE_COLORS.items():
    m = df["State"] == s
    axes[1].bar(df.loc[m, "Date"], np.ones(m.sum()), color=c, alpha=0.85, label=s, width=2)
axes[1].set_yticks([]); axes[1].set_xlabel("Date")
axes[1].set_title("(B) State Classification"); axes[1].legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_state_sequence.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 3 saved: fig3_state_sequence.png")


# ================================================================
# 4.  BUILD MARKOV CHAIN
# ================================================================
print("="*62)
print("  STEP 4: Markov Chain Construction")
print("="*62)

STATES = ["Increase", "Decrease", "Stable"]

# Count transitions
trans_count = pd.DataFrame(0, index=STATES, columns=STATES)
seq = df["State"].tolist()
for t in range(len(seq) - 1):
    trans_count.loc[seq[t], seq[t+1]] += 1

# Normalize -> probability matrix
P = trans_count.div(trans_count.sum(axis=1), axis=0)

print("\n  Transition Count Matrix:")
print(trans_count.to_string())
print("\n  Transition Probability Matrix P:")
print(P.round(4).to_string())
print()


# ================================================================
# 5.  ANALYSIS: STEADY STATE & PREDICTIONS
# ================================================================
print("="*62)
print("  STEP 5: Steady-State Distribution & Predictions")
print("="*62)

# Steady-state via left eigenvector (eigenvalue = 1)
evals, evecs = eig(P.values.T)
idx = np.argmin(np.abs(evals - 1.0))
pi_raw = np.real(evecs[:, idx])
pi = pi_raw / pi_raw.sum()
pi_s = pd.Series(pi, index=STATES)

print("\n  Steady-State Distribution pi:")
for s in STATES:
    print(f"    pi({s:<10}) = {pi_s[s]:.4f}  ({pi_s[s]*100:.2f}%)")

# Verify: pi @ P == pi
pi_check = pi_s @ P
ok = all(abs(pi_check[s] - pi_s[s]) < 1e-6 for s in STATES)
print(f"\n  Verification (pi @ P = pi): {ok}")
for s in STATES:
    print(f"    pi_check[{s:<10}] = {pi_check[s]:.6f}  vs  pi[{s}] = {pi_s[s]:.6f}")

# Predictions
current_state = df["State"].iloc[-1]
latest_date   = df["Date"].iloc[-1]
latest_rate   = df["Rate"].iloc[-1]

print(f"\n  Latest record: {latest_date.date()} | Rate: Rs.{latest_rate:.4f} | State: {current_state}")
print(f"\n  Next-Day Probabilities given state = '{current_state}':")
next_probs = P.loc[current_state]
for s, prob in next_probs.items():
    bar = "#" * int(prob * 30)
    print(f"    P(next={s:<10}) = {prob:.4f}  ({prob*100:.1f}%)  [{bar}]")
predicted = next_probs.idxmax()
print(f"\n  Most likely next movement: {predicted}")

# N-step matrices
P_mat = P.values
P7   = pd.DataFrame(np.linalg.matrix_power(P_mat, 7),  index=STATES, columns=STATES)
P30  = pd.DataFrame(np.linalg.matrix_power(P_mat, 30), index=STATES, columns=STATES)

print("\n  P^7  (7 trading days ahead):")
print(P7.round(4).to_string())
print("\n  P^30 (30 trading days ahead):")
print(P30.round(4).to_string())
print()


# ================================================================
# 6.  VISUALIZATIONS
# ================================================================
print("="*62)
print("  STEP 6: Generating Visualization Figures")
print("="*62)

sns.set_style("whitegrid")

# Figure 4 - heatmaps
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
fig.suptitle("Markov Transition Probability Heatmaps", fontweight="bold", fontsize=12)

for ax, mat, title, cmap in [
    (axes[0], P,   "1-Step P",    "Blues"),
    (axes[1], P7,  "7-Step P^7",  "Greens"),
    (axes[2], P30, "30-Step P^30","Oranges"),
]:
    sns.heatmap(mat, annot=True, fmt=".3f", cmap=cmap,
                linewidths=0.5, cbar_kws={"label":"Probability"},
                ax=ax, vmin=0, vmax=1, annot_kws={"size": 11, "weight": "bold"})
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("To State"); ax.set_ylabel("From State")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_heatmaps.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 4 saved: fig4_heatmaps.png")

# Figure 5 - steady state bar chart
fig, ax = plt.subplots(figsize=(7, 4.5))
bar_colors = ["#2E7D32", "#C62828", "#F57C00"]
bars = ax.bar(STATES, pi_s.values*100, color=bar_colors,
              edgecolor="black", lw=0.8, alpha=0.85, width=0.5)
for b, v in zip(bars, pi_s.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f"{v*100:.2f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Long-Run Probability (%)")
ax.set_title("Steady-State (Long-Run) Distribution", fontweight="bold")
ax.set_ylim(0, max(pi_s.values)*100+10)
ax.grid(axis="y", alpha=0.4)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_steady_state.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 5 saved: fig5_steady_state.png")

# Figure 6 - convergence to steady state
steps = list(range(1, 51))
conv = {s: [] for s in STATES}
init = np.array([1.0, 0.0, 0.0])  # start from Increase
for k in steps:
    d = init @ np.linalg.matrix_power(P_mat, k)
    for i, s in enumerate(STATES):
        conv[s].append(d[i])

fig, ax = plt.subplots(figsize=(9, 4.5))
for s, col in [("Increase","#2E7D32"),("Decrease","#C62828"),("Stable","#F57C00")]:
    ax.plot(steps, conv[s], color=col, lw=2, label=s)
    ax.axhline(pi_s[s], color=col, ls="--", lw=1, alpha=0.6)
ax.set_xlabel("Step (trading days)")
ax.set_ylabel("Probability")
ax.set_title("Convergence to Steady State  (starting state = Increase)", fontweight="bold")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_convergence.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 6 saved: fig6_convergence.png")

# Figure 7 - descriptive statistics table
desc_r = df["Rate"].describe()
desc_p = df["Pct_Change"].describe()
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis("off")
tdata = [
    ["Statistic",  "Exchange Rate (Rs./USD)", "Daily % Change"],
    ["Count",      f"{int(desc_r['count']):,}", f"{int(desc_p['count']):,}"],
    ["Mean",       f"Rs.{desc_r['mean']:.4f}", f"{desc_p['mean']:.4f}%"],
    ["Std Dev",    f"Rs.{desc_r['std']:.4f}",  f"{desc_p['std']:.4f}%"],
    ["Min",        f"Rs.{desc_r['min']:.4f}",  f"{desc_p['min']:.4f}%"],
    ["25th pctile",f"Rs.{desc_r['25%']:.4f}",  f"{desc_p['25%']:.4f}%"],
    ["Median",     f"Rs.{desc_r['50%']:.4f}",  f"{desc_p['50%']:.4f}%"],
    ["75th pctile",f"Rs.{desc_r['75%']:.4f}",  f"{desc_p['75%']:.4f}%"],
    ["Max",        f"Rs.{desc_r['max']:.4f}",  f"{desc_p['max']:.4f}%"],
    ["Skewness",   f"{df['Rate'].skew():.4f}",  f"{df['Pct_Change'].skew():.4f}"],
    ["Kurtosis",   f"{df['Rate'].kurt():.4f}",  f"{df['Pct_Change'].kurt():.4f}"],
]
t = ax.table(cellText=tdata[1:], colLabels=tdata[0], loc="center", cellLoc="center")
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
for j in range(3):
    t[(0, j)].set_facecolor("#1565C0")
    t[(0, j)].set_text_props(color="white", fontweight="bold")
ax.set_title("Descriptive Statistics Summary", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig7_stats_table.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Fig 7 saved: fig7_stats_table.png")


# ================================================================
# 7.  FINAL SUMMARY PRINTOUT
# ================================================================
print()
print("="*62)
print("  PROJECT SUMMARY")
print("="*62)
print(f"\n  Dataset         : {len(df):,} trading days")
print(f"  Date range      : {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"  Stable threshold: +/-{THRESHOLD}%")
print(f"\n  ADF (levels)    : p={p_l:.4f}  ->  {conc_l}")
print(f"  ADF (returns)   : p={p_r:.4f}  ->  {conc_r}")
print(f"\n  State frequencies:")
for s in STATES:
    c = state_counts.get(s, 0)
    print(f"    {s:<10}: {c:5d}  ({c/len(df)*100:.1f}%)")
print(f"\n  Steady-state pi:")
for s in STATES:
    print(f"    {s:<10}: {pi_s[s]:.4f}  ({pi_s[s]*100:.2f}%)")
print(f"\n  Latest state ({latest_date.date()}): {current_state}")
print(f"  Predicted next  : {predicted}  (prob={next_probs[predicted]:.4f})")
print(f"\n  Output directory: {OUTPUT_DIR}/")
print("  All steps complete.")
print("="*62)
