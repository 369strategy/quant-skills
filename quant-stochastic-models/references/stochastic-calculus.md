# Stochastic calculus for trading

Contents: Brownian motion, Ito, GBM, realised variance, OU, change of measure, HJB, jumps, simulation.

## Brownian motion

W(t) - W(s) is normal with mean 0 and variance t - s, independent of the past. Moves scale with the square root of time: daily vol = annual / sqrt(365). It crosses a level infinitely often once it reaches it, so any rule "act every time it crosses" pays unlimited costs. Use bands.

Reflection: P(max up to T > b) = 2 P(W(T) > b). This is why touching is about twice as likely as finishing.

## Ito's lemma

For dX = a dt + b dW and smooth f(t, X):

df = (f_t + a f_x + 1/2 b^2 f_xx) dt + b f_x dW

The extra 1/2 b^2 f_xx exists because (dW)^2 = dt, which is not negligible. Every "surprising" term in finance (vol drag, gamma P&L, convexity) is this one.

## GBM

dS = mu S dt + sigma S dW. With f = log S: d log S = (mu - sigma^2/2) dt + sigma dW.

- Mean grows at mu, the median at mu - sigma^2/2. With mu = 10% and sigma = 80%, the typical path loses 22% a year in log terms.
- Leverage L: log growth = L mu - L^2 sigma^2 / 2. Best L = mu / sigma^2, the Kelly fraction.
- Leveraged product: (1+R)^L exp(-(L^2 - L)/2 * variance). L = 3 gives a factor of 3, L = -1 gives 1, L = -3 gives 6.

## Realised variance and hedging

Sum of squared log returns tends to the integral of sigma^2 dt. Finer sampling improves vol and does nothing for drift; below about a minute, bounce takes over.

Delta-hedged option sold at implied vol i, realised r: P&L = integral of 1/2 Gamma S^2 (i^2 - r^2) dt. The path decides, through Gamma.

## Ornstein-Uhlenbeck

dX = kappa (theta - X) dt + sigma dW. Half-life ln 2 / kappa, long-run sd = sigma / sqrt(2 kappa). Sampled every dt it is exactly AR(1) with phi = exp(-kappa dt).

Carry from reversion now: kappa (theta - X) per unit time, against risk sigma sqrt(dt). Very close to the mean there is nothing to earn, whatever the z-score of the past says.

## Change of measure (Girsanov)

Under the pricing measure the drift mu is replaced by r (or 0 for a perp or futures price); volatility is unchanged. So:

- option prices tell volatility and risk-neutral odds, not the direction
- risk-neutral P = real P adjusted for risk premium. For equity crashes implied is above real; do not call that gap an arbitrage

## Stochastic control (HJB)

Value V(t, x), control u, dx = a(x,u) dt + b(x,u) dW, running reward g:

0 = V_t + max over u of [ g(x,u) + a V_x + 1/2 b^2 V_xx ]

Recipe: write state and control; write HJB; take the first-order condition in u; guess the shape of V (exponential utility: V = -exp(-gamma (cash + q s)) * something); solve what is left. No closed form: discretise into a Markov decision process and call `solve_mdp`.

| Problem | Control | Result |
|---|---|---|
| Merton | fraction invested | (mu - r) / (gamma sigma^2) |
| Avellaneda-Stoikov, GLFT | bid and ask distance | skew quotes against inventory |
| Almgren-Chriss | selling speed | sinh curve, faster when risk-averse |
| Trading costs + mean reversion | target position | trade part-way toward the target |
| Fixed cost per trade | when to act | do nothing inside a band |

## Jumps

dS/S = mu dt + sigma dW + (J - 1) dN. Hedging and stops do not work through a jump: fills happen after it. A stop at -5% with a -30% gap loses 30%. For sizing, include the jump as a scenario.

## Simulation

- Use the exact step for GBM and OU (`simulate_gbm`, `simulate_ou`), not Euler.
- Barriers checked at grid times miss crossings: use `monitor_dt` or `bridge_touch_probability`.
- Monte Carlo error = sd / sqrt(paths). Print it. Same seed when comparing two rules.
