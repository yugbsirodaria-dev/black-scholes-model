import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import datetime
import yfinance as yf
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ─────────────────────────────────────────────
# 1.  Fetch live market data
# ─────────────────────────────────────────────
ticker = yf.Ticker("SPY")  # SPY (S&P 500 ETF) — ^GSPC index has no options in yfinance
spot   = ticker.history(period="1d")["Close"].iloc[-1]
print(f"SPX Spot: {spot:.2f}")

# FIX 2 & 3: Dynamically pick the nearest future expiry instead of hardcoding
# a past date, which also caused T=0 (division by zero in BS formula)
today            = datetime.date.today()
future_expiries  = [e for e in ticker.options
                    if datetime.date.fromisoformat(e) > today]
if not future_expiries:
    raise ValueError("No future expiries available from yfinance")
# Pick expiry closest to 90 days out — enough time value to reveal the smile clearly
target_days = 90
expiry = min(future_expiries,
             key=lambda e: abs((datetime.date.fromisoformat(e) - today).days - target_days))
print(f"Using expiry: {expiry}")

chain  = ticker.option_chain(expiry)
df     = chain.calls
df     = df[df["lastPrice"] > 0].reset_index(drop=True)
df     = df[(df["strike"] >= spot * 0.80) &
            (df["strike"] <= spot * 1.20)].reset_index(drop=True)

K_market      = df["strike"].values
market_prices = df["lastPrice"].values

# Time to expiry — min 1 day to prevent T=0 edge case
expiry_date = datetime.date.fromisoformat(expiry)
T = max((expiry_date - today).days / 365.0, 1 / 365.0)
print(f"T = {T:.4f} years  ({(expiry_date - today).days} days to expiry)")

# ─────────────────────────────────────────────
# 2.  Black-Scholes helpers
# ─────────────────────────────────────────────
# FIX 5: Single bs_call definition (original had two conflicting signatures)
def bs_call(K, S=None, T=T, r=0.05, sigma=0.20):
    """BS call price — spot fixed, strike K is the variable."""
    S = S if S is not None else spot
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bs_call_price(S, K, T, r, sigma):
    """Full-parameter BS call — used by IV solver and calibration."""
    if sigma <= 0 or T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# FIX 4: Single implied_vol definition — kept the robust version with bounds check
# (original defined it twice; the second overwrote the first, losing the guard)
def implied_vol(market_price, S, K, T, r=0.05):
    """Brent's method IV solver; returns NaN when no solution exists."""
    intrinsic = max(S - K * np.exp(-r * T), 0)
    if market_price <= intrinsic + 1e-4 or market_price >= S:
        return np.nan
    try:
        return brentq(
            lambda sigma: bs_call_price(S, K, T, r, sigma) - market_price,
            1e-4, 5.0, maxiter=200
        )
    except Exception:
        return np.nan

# ─────────────────────────────────────────────
# 3.  Flat-vol BS prices and metrics
# ─────────────────────────────────────────────
K_range   = np.linspace(K_market.min(), K_market.max(), 200)
bs_curve  = bs_call(K_range)
bs_market = bs_call(K_market)

pricing_error = market_prices - bs_market

mae     = mean_absolute_error(market_prices, bs_market)
rmse    = np.sqrt(mean_squared_error(market_prices, bs_market))
max_err = np.max(np.abs(pricing_error))
ss_res  = np.sum((market_prices - bs_market) ** 2)
ss_tot  = np.sum((market_prices - np.mean(market_prices)) ** 2)
r2      = 1 - ss_res / ss_tot

# ─────────────────────────────────────────────
# 4.  Plot 1 — BS vs Market Prices + Error bars
# ─────────────────────────────────────────────
BG, ACCENT, BLUE, GREEN, RED, TEXT = \
    "#1a2340", "#f0a500", "#4a90d9", "#2ecc71", "#e74c3c", "#e0e0e0"

fig = plt.figure(figsize=(16, 10), facecolor=BG)
fig.suptitle("BS Model vs Market Prices – Empirical Comparison",
             color=ACCENT, fontsize=15, fontweight="bold", y=0.97)

gs = gridspec.GridSpec(2, 2, figure=fig,
                       height_ratios=[3, 1],
                       hspace=0.35, wspace=0.35)

ax_left  = fig.add_subplot(gs[0, 0])
ax_right = fig.add_subplot(gs[0, 1])

for ax in [ax_left, ax_right]:
    ax.set_facecolor("#0d1526")
    ax.tick_params(colors=TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a3a5a")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(True, color="#1e2e50", linewidth=0.5)

ax_left.plot(K_range, bs_curve, color=BLUE, lw=2, label="BS Price (σ=20%)")
ax_left.scatter(K_market, market_prices, color=ACCENT,
                s=40, zorder=5, label="Market Price")
ax_left.set_xlabel("Strike Price  K")
ax_left.set_ylabel("Option Price")
ax_left.set_title("BS vs Market Prices", color=TEXT, fontsize=10)
ax_left.legend(facecolor="#0d1526", edgecolor="#2a3a5a",
               labelcolor=TEXT, fontsize=8)

bar_width = (K_market[-1] - K_market[0]) / len(K_market) * 0.8
colors_bar = [GREEN if e >= 0 else RED for e in pricing_error]
ax_right.bar(K_market, pricing_error, width=bar_width,
             color=colors_bar, alpha=0.85)
ax_right.axhline(0, color=TEXT, linewidth=0.8, linestyle="--")
ax_right.set_xlabel("Strike Price  K")
ax_right.set_ylabel("Error ($)")
ax_right.set_title("Pricing Error (Market − BS)", color=TEXT, fontsize=10)

# Hide the two bottom GridSpec cells and replace with metric boxes
for col in range(2):
    fig.add_subplot(gs[1, col]).set_visible(False)

metrics = [
    (f"~${mae:.2f}",     "MAE",       "Mean Abs Error",  "#2a3a5a"),
    (f"~${rmse:.2f}",    "RMSE",      "Root Mean Sq",    "#2a3a5a"),
    (f"~${max_err:.1f}", "Max Error", "Peak deviation",  "#2a3a5a"),
    (f"{r2:.3f}",        "R²",        "Fit quality",     "#2a3a5a"),
]

for i, (val, label, sub, bg) in enumerate(metrics):
    x0 = 0.05 + i * 0.235
    ax_box = fig.add_axes([x0, 0.04, 0.21, 0.17])
    ax_box.set_facecolor(bg)
    ax_box.set_xticks([]); ax_box.set_yticks([])
    for sp in ax_box.spines.values():
        sp.set_edgecolor("#3a4f7a")
    ax_box.text(0.5, 0.62, val,   transform=ax_box.transAxes,
                ha="center", va="center", fontsize=16, fontweight="bold", color=TEXT)
    ax_box.text(0.5, 0.35, label, transform=ax_box.transAxes,
                ha="center", va="center", fontsize=10, color=ACCENT, fontweight="bold")
    ax_box.text(0.5, 0.12, sub,   transform=ax_box.transAxes,
                ha="center", va="center", fontsize=7.5, color="#8899bb")

plt.savefig("bs_empirical_comparison.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"\nMAE={mae:.4f}  RMSE={rmse:.4f}  MaxErr={max_err:.4f}  R²={r2:.4f}")

# ─────────────────────────────────────────────
# 5.  Implied volatility analysis
# ─────────────────────────────────────────────
iv_list  = [implied_vol(mp, spot, k, T) for mp, k in zip(market_prices, K_market)]
iv_array = np.array(iv_list)

mask         = ~np.isnan(iv_array)
K_clean      = K_market[mask]
iv_clean     = iv_array[mask]
market_clean = market_prices[mask]

bs_iv_prices = np.array([bs_call_price(spot, K, T, 0.05, iv)
                          for K, iv in zip(K_clean, iv_clean)])

mae_flat = mean_absolute_error(market_clean, bs_call(K_clean))
mae_iv   = mean_absolute_error(market_clean, bs_iv_prices)
r2_flat  = 1 - np.sum((market_clean - bs_call(K_clean)) ** 2) / \
               np.sum((market_clean - np.mean(market_clean)) ** 2)
r2_iv    = 1 - np.sum((market_clean - bs_iv_prices) ** 2) / \
               np.sum((market_clean - np.mean(market_clean)) ** 2)

print(f"\nFlat Vol    — MAE: ${mae_flat:.2f}   R²: {r2_flat:.3f}")
print(f"Implied Vol — MAE: ${mae_iv:.4f}   R²: {r2_iv:.3f}")

# ─────────────────────────────────────────────
# 6.  Plot 2 — Flat vol vs IV vs Smile
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6), facecolor=BG)
fig.suptitle("BS Model: Flat Volatility vs Implied Volatility vs Market",
             color=ACCENT, fontsize=14, fontweight="bold")

for ax in axes:
    ax.set_facecolor("#0d1526")
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#2a3a5a")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(True, color="#1e2e50", linewidth=0.5)

axes[0].scatter(K_clean, market_clean, color=ACCENT, s=15, label="Market", zorder=5)
axes[0].plot(np.sort(K_clean), bs_call(np.sort(K_clean)), color=BLUE, lw=2, label="BS (σ=20%)")
axes[0].set_title(f"Flat Vol BS  |  MAE=${mae_flat:.0f}  R²={r2_flat:.3f}",
                  color=TEXT, fontsize=10)
axes[0].set_xlabel("Strike Price K")
axes[0].set_ylabel("Option Price")
axes[0].legend(facecolor="#0d1526", labelcolor=TEXT, fontsize=8)

axes[1].scatter(K_clean, market_clean, color=ACCENT, s=15, label="Market", zorder=5)
axes[1].scatter(K_clean, bs_iv_prices, color=GREEN, s=15,
                label="BS (per-strike IV)", zorder=4, marker="^")
axes[1].set_title(f"Implied Vol BS  |  MAE=${mae_iv:.2f}  R²={r2_iv:.3f}",
                  color=TEXT, fontsize=10)
axes[1].set_xlabel("Strike Price K")
axes[1].legend(facecolor="#0d1526", labelcolor=TEXT, fontsize=8)

axes[2].plot(K_clean, iv_clean * 100, color=ACCENT, lw=2)
axes[2].axvline(spot, color=BLUE, linestyle="--", lw=1, label=f"ATM (~{spot:.0f})")
axes[2].set_title("Implied Volatility Smile", color=TEXT, fontsize=10)
axes[2].set_xlabel("Strike Price K")
axes[2].set_ylabel("Implied Volatility (%)")
axes[2].legend(facecolor="#0d1526", labelcolor=TEXT, fontsize=8)

plt.tight_layout()
plt.savefig("bs_vs_iv_comparison.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.show()

# ─────────────────────────────────────────────
# 7.  Calibration — find optimal flat sigma
# ─────────────────────────────────────────────
def objective(sigma):
    predicted = np.array([bs_call_price(spot, k, T, 0.05, sigma) for k in K_market])
    return np.sqrt(np.mean((market_prices - predicted) ** 2))

result        = minimize_scalar(objective, bounds=(0.01, 2.0), method="bounded")
sigma_optimal = result.x
print(f"\nOptimal sigma: {sigma_optimal:.4f} ({sigma_optimal * 100:.2f}%)")

bs_optimal       = np.array([bs_call_price(spot, k, T, 0.05, sigma_optimal) for k in K_market])
bs_curve_optimal = np.array([bs_call_price(spot, k, T, 0.05, sigma_optimal) for k in K_range])

mae_default  = mean_absolute_error(market_prices, bs_market)
mae_optimal  = mean_absolute_error(market_prices, bs_optimal)
rmse_default = np.sqrt(mean_squared_error(market_prices, bs_market))
rmse_optimal = np.sqrt(mean_squared_error(market_prices, bs_optimal))
r2_default   = 1 - np.sum((market_prices - bs_market) ** 2) / \
                   np.sum((market_prices - np.mean(market_prices)) ** 2)
r2_optimal   = 1 - np.sum((market_prices - bs_optimal) ** 2) / \
                   np.sum((market_prices - np.mean(market_prices)) ** 2)

print(f"Default σ=20%        → MAE=${mae_default:.2f}  RMSE=${rmse_default:.2f}  R²={r2_default:.3f}")
print(f"Optimal σ={sigma_optimal*100:.1f}%  → MAE=${mae_optimal:.2f}  RMSE=${rmse_optimal:.2f}  R²={r2_optimal:.3f}")

# ─────────────────────────────────────────────
# 8.  Plot 3 — Before vs After calibration
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
fig.suptitle("BS Model Calibration — Finding the Optimal Volatility",
             color=ACCENT, fontsize=14, fontweight="bold")

for ax in axes:
    ax.set_facecolor("#0d1526")
    ax.tick_params(colors=TEXT, labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor("#2a3a5a")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(True, color="#1e2e50", linewidth=0.5)

axes[0].scatter(K_market, market_prices, color=ACCENT, s=20,
                label="Market Price", zorder=5)
axes[0].plot(K_range, bs_curve, color=BLUE, lw=2, label="BS (σ=20.0%)")
axes[0].set_title(f"Default σ=20%  |  MAE=${mae_default:.2f}  R²={r2_default:.3f}",
                  color=TEXT, fontsize=11)
axes[0].set_xlabel("Strike Price K")
axes[0].set_ylabel("Option Price")
axes[0].legend(facecolor="#0d1526", labelcolor=TEXT, fontsize=9)

axes[1].scatter(K_market, market_prices, color=ACCENT, s=20,
                label="Market Price", zorder=5)
axes[1].plot(K_range, bs_curve_optimal, color=GREEN, lw=2,
             label=f"BS (σ={sigma_optimal * 100:.1f}% — calibrated)")
axes[1].set_title(f"Calibrated σ={sigma_optimal*100:.1f}%  |  MAE=${mae_optimal:.2f}  R²={r2_optimal:.3f}",
                  color=TEXT, fontsize=11)
axes[1].set_xlabel("Strike Price K")
axes[1].legend(facecolor="#0d1526", labelcolor=TEXT, fontsize=9)

plt.tight_layout()
plt.savefig("bs_calibrated.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.show()
