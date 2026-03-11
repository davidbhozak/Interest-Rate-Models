import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# CONFIGURATION
N_PATHS = 1000       # number of Monte Carlo paths
T = 10               # years to simulate
dt = 1/252           # daily steps
N_STEPS = int(T/dt)  # total steps

# Current short rate (Fed)
r0 = 0.0375

print("Interest Rate Models & Bond Pricing")
print(f"Simulating {N_PATHS} paths over {T} years ({N_STEPS} steps)")
print(f"Starting rate: {r0*100:.2f}%")

# STEP 1: Vasicek Model
# dr = kappa*(theta - r)*dt + sigma*dW
# kappa = mean reversion speed
# theta = long run mean rate
# sigma = volatility

kappa = 0.5    # mean reversion speed
theta = 0.04   # long run mean (4%)
sigma = 0.01   # volatility

np.random.seed(42)
rates_vasicek = np.zeros((N_PATHS, N_STEPS))
rates_vasicek[:, 0] = r0

for t in range(1, N_STEPS):
    dW = np.random.normal(0, np.sqrt(dt), N_PATHS)
    rates_vasicek[:, t] = (rates_vasicek[:, t-1] 
                          + kappa * (theta - rates_vasicek[:, t-1]) * dt 
                          + sigma * dW)

print(f"Vasicek simulation complete")
print(f"Mean final rate: {rates_vasicek[:, -1].mean()*100:.2f}%")
print(f"Std final rate:  {rates_vasicek[:, -1].std()*100:.2f}%")
print(f"Min final rate:  {rates_vasicek[:, -1].min()*100:.2f}%")
print(f"Max final rate:  {rates_vasicek[:, -1].max()*100:.2f}%")

# Plot
time_axis = np.linspace(0, T, N_STEPS)
plt.figure(figsize=(14, 6))
plt.plot(time_axis, rates_vasicek[:50].T * 100, alpha=0.3, linewidth=0.8)
plt.axhline(theta * 100, color="red", linestyle="--", linewidth=2, label=f"Long run mean ({theta*100:.1f}%)")
plt.axhline(r0 * 100, color="black", linestyle="--", linewidth=1, label=f"Start rate ({r0*100:.2f}%)")
plt.xlabel("Years")
plt.ylabel("Interest Rate (%)")
plt.title("Vasicek Model — 50 Simulated Rate Paths")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("vasicek_paths.png")
plt.show()

# STEP 2: CIR Model
# dr = kappa*(theta - r)*dt + sigma*sqrt(r)*dW
# same parameters but volatility scales with sqrt(r)
# this prevents negative rates

kappa_cir = 0.5
theta_cir = 0.035
sigma_cir = 0.08  # higher sigma because sqrt(r) dampens it

np.random.seed(42)
rates_cir = np.zeros((N_PATHS, N_STEPS))
rates_cir[:, 0] = r0

for t in range(1, N_STEPS):
    dW = np.random.normal(0, np.sqrt(dt), N_PATHS)
    r_prev = rates_cir[:, t-1]
    rates_cir[:, t] = (r_prev 
                      + kappa_cir * (theta_cir - r_prev) * dt 
                      + sigma_cir * np.sqrt(np.maximum(r_prev, 0)) * dW)
    rates_cir[:, t] = np.maximum(rates_cir[:, t], 0)  # floor at zero

print(f"\nCIR simulation complete")
print(f"Mean final rate: {rates_cir[:, -1].mean()*100:.2f}%")
print(f"Std final rate:  {rates_cir[:, -1].std()*100:.2f}%")
print(f"Min final rate:  {rates_cir[:, -1].min()*100:.2f}%")
print(f"Max final rate:  {rates_cir[:, -1].max()*100:.2f}%")

# Plot both side by side
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(time_axis, rates_vasicek[:50].T * 100, alpha=0.3, linewidth=0.8)
axes[0].axhline(theta * 100, color="red", linestyle="--", linewidth=2, label=f"Long run mean ({theta*100:.1f}%)")
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Vasicek Model")
axes[0].set_xlabel("Years")
axes[0].set_ylabel("Interest Rate (%)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(time_axis, rates_cir[:50].T * 100, alpha=0.3, linewidth=0.8)
axes[1].axhline(theta_cir * 100, color="red", linestyle="--", linewidth=2, label=f"Long run mean ({theta_cir*100:.1f}%)")
axes[1].axhline(0, color="black", linewidth=1)
axes[1].set_title("CIR Model")
axes[1].set_xlabel("Years")
axes[1].set_ylabel("Interest Rate (%)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle("Vasicek vs CIR — 50 Simulated Rate Paths", fontsize=14)
plt.tight_layout()
plt.savefig("vasicek_vs_cir.png")
plt.show()

# STEP 3: Zero Coupon Bond Pricing via Monte Carlo
# Price of a zero coupon bond = E[exp(-integral of r dt)]
# i.e. average of discounted paths

maturities = [1, 2, 3, 5, 7, 10]  # years

print("\nZero Coupon Bond Prices (per $1 face value):")
print(f"{'Maturity':<12} {'Vasicek':>10} {'CIR':>10} {'Vasicek Yield':>15} {'CIR Yield':>12}")
print("-" * 60)

vasicek_yields = []
cir_yields = []

for mat in maturities:
    steps = int(mat / dt)
    
    # Vasicek: discount factor for each path
    disc_vasicek = np.exp(-np.sum(rates_vasicek[:, :steps], axis=1) * dt)
    price_vasicek = np.mean(disc_vasicek)
    yield_vasicek = -np.log(price_vasicek) / mat
    
    # CIR: discount factor for each path
    disc_cir = np.exp(-np.sum(rates_cir[:, :steps], axis=1) * dt)
    price_cir = np.mean(disc_cir)
    yield_cir = -np.log(price_cir) / mat
    
    vasicek_yields.append(yield_vasicek)
    cir_yields.append(yield_cir)
    
    print(f"{mat:<12} {price_vasicek:>10.4f} {price_cir:>10.4f} {yield_vasicek*100:>14.2f}% {yield_cir*100:>11.2f}%")

# Plot implied yield curves
plt.figure(figsize=(10, 6))
plt.plot(maturities, [y*100 for y in vasicek_yields], "o-", label="Vasicek", linewidth=2)
plt.plot(maturities, [y*100 for y in cir_yields], "s-", label="CIR", linewidth=2)
plt.axhline(r0*100, color="black", linestyle="--", label=f"Current rate ({r0*100:.2f}%)")
plt.xlabel("Maturity (Years)")
plt.ylabel("Yield (%)")
plt.title("Implied Yield Curves — Vasicek vs CIR")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("implied_yield_curves.png")
plt.show()

def market_discount(T):
    yield_interp = np.interp(T, market_maturities, market_yields)
    return np.exp(-yield_interp * T)

def market_forward_rate(t, dt=0.001):
    return -(np.log(market_discount(t + dt)) - np.log(market_discount(t))) / dt

# STEP 4 FIX: Calibrate Hull-White to market curve
from scipy.optimize import minimize

def hw_bond_price_analytical(t, kappa, sigma, r0, market_maturities, market_yields):
    """Hull-White analytical bond price"""
    f0 = np.interp(t, market_maturities, market_yields)
    B = (1 - np.exp(-kappa * t)) / kappa
    P_market_t = np.exp(-np.interp(t, market_maturities, market_yields) * t)
    A = P_market_t * np.exp(B * f0 - (sigma**2 / (4*kappa)) * B**2 * (1 - np.exp(-2*kappa*t)))
    return A * np.exp(-B * r0)

market_maturities = np.array([1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10])
market_yields = np.array([0.0427, 0.0424, 0.0412, 0.0392, 0.0381, 0.0378, 0.0381, 0.0385, 0.0390])

def calibration_error(params):
    kappa, sigma = params
    if kappa <= 0 or sigma <= 0:
        return 1e10
    errors = []
    for mat in market_maturities:
        model_price = hw_bond_price_analytical(mat, kappa, sigma, r0, market_maturities, market_yields)
        market_price = np.exp(-np.interp(mat, market_maturities, market_yields) * mat)
        errors.append((model_price - market_price)**2)
    return np.sum(errors)

result = minimize(calibration_error, x0=[0.1, 0.01], method="Nelder-Mead")
kappa_hw_cal, sigma_hw_cal = result.x
print(f"\nCalibrated Hull-White parameters:")
print(f"  kappa: {kappa_hw_cal:.4f}")
print(f"  sigma: {sigma_hw_cal:.4f}")

# Plot with calibrated HW
hw_yields_cal = []
for mat in maturities:
    price = hw_bond_price_analytical(mat, kappa_hw_cal, sigma_hw_cal, r0, market_maturities, market_yields)
    hw_yields_cal.append(-np.log(price) / mat)

plt.figure(figsize=(12, 6))
plt.plot(market_maturities, market_yields*100, "ko-", linewidth=2, markersize=8, label="Market (actual)")
plt.plot(maturities, [y*100 for y in vasicek_yields], "b--", linewidth=2, label="Vasicek")
plt.plot(maturities, [y*100 for y in cir_yields], "s--", color="orange", linewidth=2, label="CIR")
plt.plot(maturities, [y*100 for y in hw_yields_cal], "g-", linewidth=2, label="Hull-White (calibrated)")
plt.xlabel("Maturity (Years)")
plt.ylabel("Yield (%)")
plt.title("Yield Curve Fit — Market vs Vasicek vs CIR vs Hull-White")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("hull_white_fit.png")
plt.show()

# STEP 5: Hull-White Monte Carlo paths
np.random.seed(42)
rates_hw_cal = np.zeros((N_PATHS, N_STEPS))
rates_hw_cal[:, 0] = r0

for t in range(1, N_STEPS):
    current_time = t * dt
    f_t = market_forward_rate(current_time)
    f_dt = market_forward_rate(current_time + dt)
    df_dt = (f_dt - f_t) / dt
    theta_t = df_dt + kappa_hw_cal * f_t + (sigma_hw_cal**2 / (2*kappa_hw_cal)) * (1 - np.exp(-2*kappa_hw_cal*current_time))
    dW = np.random.normal(0, np.sqrt(dt), N_PATHS)
    r_prev = rates_hw_cal[:, t-1]
    rates_hw_cal[:, t] = (r_prev 
                         + (theta_t - kappa_hw_cal * r_prev) * dt 
                         + sigma_hw_cal * dW)

plt.figure(figsize=(14, 6))
plt.plot(time_axis, rates_hw_cal[:50].T * 100, alpha=0.3, linewidth=0.8)
plt.axhline(r0*100, color="black", linestyle="--", linewidth=1.5, label=f"Start rate ({r0*100:.2f}%)")
plt.axhline(market_yields[-1]*100, color="red", linestyle="--", linewidth=1.5, label=f"10Y market yield ({market_yields[-1]*100:.2f}%)")
plt.xlabel("Years")
plt.ylabel("Interest Rate (%)")
plt.title("Hull-White Model — 50 Simulated Rate Paths (Calibrated)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("hull_white_paths.png")
plt.show()

print("\nDone! Output files:")
print("  vasicek_paths.png")
print("  vasicek_vs_cir.png")
print("  implied_yield_curves.png")
print("  hull_white_fit.png")
print("  hull_white_paths.png")