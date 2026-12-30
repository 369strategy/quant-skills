# Costs first

Most small edges are smaller than their costs, so the cost decides the verdict more often than the test does. Ask, measure if allowed, then test.

## What to ask

One message, short. Example:

> Before I test this I need a few answers:
> 1. Which exchange, broker or data feed do you use?
> 2. Your maker and taker fee there?
> 3. The median and average spread you see on these assets?
> 4. Your usual order size, and market or limit orders?
> 5. Where will it run, and do you know its delay, median and p99?
> 6. May I look for spread history there? If there is none, do you want a recorder, and for which source?
> 7. How sure should the result be: 90%, 95%, 99%, several of them, or another number?

"I don't know" is a normal answer: then question 6 matters most. Do not guess the fee tier; quote the source's public fee page and say it is the base tier. Take spot, perps, builder fees and commissions per share separately. Delay: `references/latency-first.md`.

## Where the numbers come from, best first

1. **The user's own fills** with the mid at the moment of decision: `cost_from_fills`. Ask for an export (CSV). Never ask for or read a key, and never log in.
2. **History from the source the user named**: look in its current documentation for past quotes or order books (API or download pages). Quotes: `spread_stats`.
3. **A recorder**, when that history does not exist, is too coarse or costs money the user does not want to spend. Ask; do not start one unasked.

What to expect:

| Source | History of spread or order book |
|---|---|
| Exchange live API | almost always only the book of this moment |
| Exchange download pages | sometimes old books, depth or best prices; check which years really exist |
| Paid data feeds | usually complete; ask before anything that costs money |
| Brokers | behind the user's login: ask for an export, a data connector already in this session, or the broker's own program running on the user's computer |
| Candles | no spread in them. High minus low is not the spread |

Look once even when the user says there is no history: free archives are easy to miss. Then tell them and let them choose between it and a recorder. Say what was found and what was not, with the page it came from. Do not claim from memory that something exists or does not.

## Building the recorder

Nothing about any exchange is built in, so it works with whatever the user chooses.

1. **Ask what they want** (offer the options, they pick):

   | Question | Options and what they mean |
   |---|---|
   | Which source? | the exchange, broker or feed they trade on; another one only if they say so |
   | Which markets? | |
   | How often? | every change: needed for anything about delay, market making or a signal that lives for seconds; large files: the whole book of a busy market can take several GB a day, best prices far less. Every 1 to 10 seconds: fine for spread and slippage. Every minute or slower: small files, only the rough level, misses short spikes. Or any number of seconds |
   | How long? | a day covers every hour, a week adds the weekend; stocks: whole sessions with the open and close. Or their own time |
   | How sure, how precise? | see step 5 |
   | Where to? | which computer (it must stay on), which folder |

2. **Write the connection**: copy `assets/source_template.py` into the user's project and fill it in from the source's current documentation. Public data only. No keys in the file, no orders. A source that needs a login: use the broker's own local program if the user has it running, otherwise ask for an export.
3. **Test it** and compare the price and the size at the best level with the source's website. If the sizes differ, look for a wrong unit first, then for a second book: some exchanges show extra offers to people trading by hand that API orders do not get. Ask which way the user trades and record that book. Do not record before it says READY:
   ```bash
   python ~/.claude/skills/quant-microstructure/scripts/check_source.py --source my_source.py --symbol SYMBOL
   ```
4. **Record** with the user's numbers; the commands refuse to run without them:
   ```bash
   python ~/.claude/skills/quant-microstructure/scripts/record_book.py --source my_source.py --symbols SYMBOL --every SECONDS --minutes MINUTES --out books.jsonl
   python ~/.claude/skills/quant-microstructure/scripts/record_quotes.py --source my_source.py --symbol SYMBOL --every 0 --minutes MINUTES --out quotes.csv
   ```
   The first saves the book (spread and slippage), the second only the best prices (`--every 0` = every change, in both; the whole book then needs `book_feed` and `book_update` in the connection file). A file stops growing at 500 MB; for long or many-market runs set `--max-mb`. Before a long run, record two minutes and tell the user the size per day from that. `real_every` shows the pace reached: if the source cannot keep up, or its limits forbid the frequency they asked for, say so and let them choose again.
5. **Long enough?** `cost_range(books, size, fee_bp, conf=[...])` gives the range of the average cost at each level of certainty, and `hours_for_10pct`, how long to record for a range of about 10%. Below 6 different hours there is no range at any level, only the average so far.

Run it in the background and start on the rest meanwhile. Blocked or rate-limited: slow down or tell the user; do not work around a block.

## Using them

- Slippage is measured from the mid and **contains half the spread**. Cost one way = fee + slippage. From quotes only: fee + half the average spread, for orders smaller than the best level.
- Put the **average** into the backtest, not the median: wide moments are paid too, and strategies like to trade in them. Run the **p90** as the stress case.
- Compare the hours: if the strategy trades at night or on news, use `by_hour` for those hours.
- Limit orders: no spread paid, but some never fill, and the filled ones are the worse ones. Use `markouts`, not a lower cost.
- Then `full_review(..., cost_bps=average)`, and once more with the bad case.

## No answer, or no permission

Go on, but do not hide it:

1. Report the break-even cost (`breakeven_cost_bps`): "the edge is gone at 6 bp one way".
2. Show the result at three assumed costs, labelled ASSUMED.
3. The verdict stays "not cleared: costs unknown".

## In the report

One line: fee, median and average spread, slippage at the user's size, where each came from (user, exchange record, recording of N hours, assumed), and what the recording missed.
