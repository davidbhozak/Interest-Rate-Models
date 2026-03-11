# Interest Rate Models & Bond Pricing

Implemented three interest rate models — Vasicek, CIR, and Hull-White — and used them to price zero coupon bonds via Monte Carlo simulation.

These are the models fixed income desks use to price bonds, swaps, and rate derivatives. Hull-White is particularly common in practice because it fits the observed market curve exactly.

## What it does
- Simulates short rate paths using Vasicek, CIR, and Hull-White
- Prices zero coupon bonds across maturities 1-10Y
- Calibrates Hull-White to real market yields using Nelder-Mead optimization
- Compares implied yield curves across all three models

## Results
Hull-White calibrated params: kappa=0.1218, sigma=0.0115 — fits market curve well from 2Y onwards.

## Stack
Python, numpy, scipy, matplotlib