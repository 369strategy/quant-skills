# Crash sizes to use when the data does not contain them

Measured on 30 December 2026 from public hourly prices (Binance spot) and daily closes (indices). "24 h" is the lowest price against the highest hourly close of the 24 hours before; "1 h" the lowest price against the open of that hour.

## Crypto

| Event | BTC peak to low / 24 h / 1 h | ETH | Others, peak to low |
|---|---|---|---|
| Covid, March 2020 | -59% / -51% / -25% | -66% / -53% / -26% | DOGE -55%, ATOM -73% |
| May 2021 | -48% / -31% / -16% | -61% / -45% / -28% | SOL -67%, DOGE -64%, ATOM -70% |
| LUNA, May 2022 | -33% / -16% / -8% | -39% / -26% / -12% | SOL -61%, DOGE -50%, ATOM -58% |
| June 2022 | -44% / -20% / -6% | -53% / -24% / -7% | SOL -40%, DOGE -41%, ATOM -42% |
| FTX, November 2022 | -27% / -18% / -8% | -36% / -27% / -8% | SOL -68%, DOGE -48%, ATOM -41% |
| August 2024 | -30% / -20% / -7% | -38% / -28% / -17% | SOL -43%, DOGE -40%, ATOM -37% |
| 10 October 2025 | -19% / -16% / -11% | -28% / -22% / -11% | SOL -29%, DOGE -65%, ATOM about -100% for a moment |
| 21 September to 5 December 2026 | -53% / -21% / -9% | -56% / -21% / -10% | SOL -58%, DOGE -61%, ATOM -58% |

### Rallies, for shorts

A short has no floor under its loss. Sharpest rise from the lowest price, January 2020 to December 2026:

| | within 24 h | within 7 days | since 2022: 24 h / 7 days |
|---|---|---|---|
| BTC | +57% | +69% | +21% / +40% |
| ETH | +62% | +80% | +37% / +62% |
| SOL | +79% | +140% | +53% / +95% |
| DOGE | +1,014% (January 2021) | +1,106% | +111% / +167% |

The +111% is the rebound after the low of 10 October 2025. "squeeze" in `crash_cases` is far milder than these: for a short in a small or meme coin, add the row by hand.

- LUNA itself went to about zero and FTX closed with the money inside: for a single coin or a single exchange the worst case is -100%.
- The low of a moment is a real price for liquidations and stops, even if it is gone a minute later, and it differs a lot between exchanges. Look at the exchange actually used, and at its mark price.
- Funding: BTC on Binance reached 0.25% per 8 hours in early 2021 and averaged about 0.06% in the first 300 periods of that year, roughly 0.18% a day paid by longs. Small coins go far beyond that. After a crash funding can turn and shorts pay.

## Stocks and others (closing prices)

| Event | Peak to low | Worst day |
|---|---|---|
| S&P 500, autumn 1987 | -34% | -20.5% |
| S&P 500, September to November 2008 | -42% | -9% |
| S&P 500, February to March 2020 | -34% | -12% |
| S&P 500, 2022 | -25% | -4% |
| S&P 500, April 2025 | -12% | -6% |
| Oil future (WTI), 20 April 2020 | price went below zero | about -306% |

Single stocks fall much more than the index, and gap overnight past any stop.

## Scenarios worth adding by hand

- The hedge leg is closed by force (auto-deleveraging) or its exchange is unreachable while the other leg stays open.
- The collateral coin loses value together with the position, or a stablecoin trades at 0.90 for a day.
- Withdrawals stop: the money is safe on paper and cannot be moved to the account that needs it.
- Spreads ten times wider at the moment of exit: `slippage_table` in quant-microstructure for normal times, then multiply.
- A pair trade where one leg is taken over or delisted.

When other events or coins matter, measure them the same way from public prices rather than recalling numbers.
