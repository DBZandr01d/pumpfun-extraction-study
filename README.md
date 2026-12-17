# Who takes the money on pump.fun — data, code and checks

An on-chain study of who wins and who loses in the first minutes of pump.fun coins, built from Solana transaction data.
Everything needed to check the headline figures is here: the sampled coins, every trading position in them, the
grouping of wallets into operators, a complete record of November bonding-curve trading, a December transaction record
for the bot wallets people name, and scripts that recompute every figure and re-check records against the chain.

## Findings

All figures cover SOL-traded pump.fun coins. They are net of trading fees, priority fees and tips. Ranges are 95% bootstrap intervals.

**May 31 – Oct 30, 2026, first 17 minutes of each coin** (a random sample of 14,732 coins, scaled to all 4,879,804):

| | SOL |
|---|---:|
| Spent on buys by all traders (every buy counted) | 96.69 M |
| All traders together, net | **−4.39 M** (−4.82 M to −4.01 M) |
| Trading fees (protocol, creator and pool) | 2.13 M |
| Priority fees, base fees and tips | 1.18 M |
| Insiders: coin creators' own positions, plus wallets selling ≥ 1% of a coin's supply they never bought, net of what the wallets that fed them paid | **+5.22 M** |
| Bots as a group (snipers, scalpers, copy-traders, arbitrage) | **−337 k** (−553 k to −127 k) |
| Creator-linked operators and bundlers | +1.33 M (+0.90 M to +1.89 M) |

**November census** (every bonding-curve trade on coins created over 9.2 days, scaled to 30 days):
- Winning bot wallets made **+32.3 k SOL**; losing bot wallets lost 52.1 k; all bots together came out **−19.7 k**.
- The top bot wallet took 14.9% of all bot winnings, the top 10 took 43.7% and the top 100 took 82.9%.

**December 14–16** (every landed transaction of 17 named bot wallets):
- `ssssswdk…` made about 149 SOL per day after failed-transaction fees.
- `sssssDdM…` made about 165.
- `MriyaNN8…`, an arbitrage bot on pools, made 380–614.

**How the insider pattern works.** Of the 10 largest "sold tokens never bought" positions, we traced 9 on-chain to the same route:
1. A wallet bought 36–44% of the supply in the block that created the coin, for about 20 SOL.
2. It sold none of that supply and transferred it to a fresh wallet.
3. The fresh wallet sold it for 216–306 SOL within 17 minutes.

**Reading.** A few elite bots make thousands of SOL a month, but bots as a group lose. The steady transfer runs from
ordinary buyers to insiders and to fees.

## Check it yourself

```
pip install -r requirements.txt
python code/verify.py              # recomputes 31 figures from the files in data/ (about a minute)
python code/verify_onchain.py 20   # re-downloads 20 December transactions from the public Solana RPC and compares them
```

`verify.py` needs only this repository. `verify_onchain.py` uses the free public endpoint `api.mainnet-beta.solana.com`.
That endpoint has no key and allows about one request per second.

Every position and transaction carries public identifiers: coin mints, wallet addresses and transaction signatures.
Any of them can be looked up on a block explorer such as Solscan or Solana Explorer.

## What is in here

| Path | Contents |
|---|---|
| `data/sample/launches.csv` | the 14,732 sampled coins: mint, creation time, creator, scaling weight |
| `data/sample/frame_months.csv` | coins created per month in the window and sampled per month (the weights) |
| `data/sample/positions.parquet` | one row per (coin, wallet) in the sample: SOL in and out, fees, tips, tokens, net result |
| `data/sample/operators.csv.gz`, `operator_summary.parquet`, `operator_links.csv.gz` | wallet → operator grouping, each operator's type and totals, and the links that grouped them |
| `data/census/wallets.parquet` | every wallet in the November curve census: positions, net SOL, type, footprint |
| `data/december/transactions.parquet` | every landed transaction of the 17 named wallets, Dec 14–16, reduced to the wallet's balance changes |
| `data/december/named_wallets_summary.csv` | per named wallet: sample, census and December figures |
| `data/figures/*.json` | the exact numbers shown in the published charts, with the code that built them |
| `data/checks/` | the independent recomputation and the on-chain trace of received-supply sales |
| `code/verify.py`, `code/verify_onchain.py` | the checks above |
| `code/pipeline/` | the scripts that built the data from raw transaction records (paths shortened; they need the raw store, which is not included) |

Column meanings are in [`DATA.md`](DATA.md).

## Method

- **Sample.** 15,000 SOL-traded coins were chosen at random (lowest sha256 of `H37base` + mint) from every coin created
  May 31 – Oct 30, 2026. 14,732 have a transaction record of their first 17 minutes, covering both the bonding curve and
  the PumpSwap pool. Totals are scaled month by month. Intervals come from 2,000 bootstrap resamples of coins within each month.
- **Accounting per position.** SOL received minus SOL spent, minus priority fees, a 5,000-lamport base fee per transaction and tips.
  Curve and pool fees are inside the SOL amounts.
  - **Tips.** The raw tip column double-counts the creator fee and, on buys, the curve's own receipt. Tips are therefore cleaned
    on sells and modelled on buys (the wallet's own sell-side tip, otherwise the month's median). The raw column is kept in the data.
  - **Fake pool prices.** Pool rows after a known decoding artifact (a fake >10× price jump) are dropped.
- **Tokens still held at +17 minutes.** Each coin's held tokens (net tokens bought, so tokens passed between wallets count
  once) are valued by selling them together into its last price state, with the proceeds shared pro rata.
- **Operators.** Wallets are joined into one operator when they are connected by any of:
  - a shared fee payer (platform relayers and shared program accounts excluded);
  - a common funding source or sweep destination (exchanges and routers excluded);
  - the same tokens passed between them;
  - identical trading fingerprints.
- **Types.** Operator types come from behaviour:
  - creator-linked or bundler: created its coins, buys in the creation block with recurring partners, or sells tokens it never bought;
  - arbitrage: round trips within one slot;
  - sniper: enters within 2 slots of creation;
  - copy-trader: follows one other operator by 1–2 slots;
  - momentum scalper: enters 3–150 slots in, holds ≤ 300 slots, trades ≥ 20 coins a day;
  - other.

  Operators with fewer than 5 sampled coins are "everyone else".
- **Insiders.** Coin creators' own positions, plus positions that sold at least 1% of a coin's supply that they never bought.
  From that, subtract what the "feeder" wallets paid for the supply. A feeder is a non-creator buyer in the creation slot
  that sold under 5% of its tokens; feeders are counted largest first, up to the tokens the coin's received-supply sellers
  sold. The rule picks up all 9 feeders traced on-chain.
- **November census.** Every bonding-curve trade on non-"mayhem" SOL coins created Nov 10–17 and Nov 22–24. Bots are
  wallets with at least 20 positions that the same rules type as bots.
- **December.** Every landed transaction of each named wallet in Dec 14–16 UTC. Profit is the wallet's SOL change
  (native plus wrapped SOL) over transactions that trade. Failed-transaction fees are estimated from each wallet's failure rate.
- **Named wallets.** Six come from a post by @TrenchDame on Dec 16, 2026 (x.com/TrenchDame/status/2133271829355577431)
  and one from a reply to it. The rest are bots examined in earlier studies, or their close relatives.

## Corrections

**2026-12-17, audit before publication:**
1. **Transferred tokens were valued twice.** When a wallet transferred tokens to another wallet that sold them, the first
   wallet's tokens were still valued as held. Fixed. This moved all traders' net from −3.60 M to −4.39 M SOL and bots
   from −301 k to −337 k.
2. **The feeders' cost was misfiled.** What the feeder wallets paid had been counted as ordinary trading; it now counts against the insiders.
3. **Small transfers are separated.** Transfers under 1% of supply, mostly creator airdrops, are now reported on their own.

All figures above are the corrected ones.

## Limits

- **The 17-minute window.** Trading after 17 minutes and on other exchanges is not covered. Coins quoted in other tokens are excluded.
- **Unrecorded failed transactions.** The sample records only landed transactions.
- **Costs not counted.** Servers, data subscriptions and private routing deals; also creator-fee income paid outside trades.
- **1.09 M SOL is not traced to a recipient.** It is mostly SOL left in curves and pools.
- **Labels are rule-based.** They can misclassify individual wallets.
- **One arbitrage-bot transaction is unexplained.** The largest December transaction of `MriyaNN8…` has a wrapped-SOL
  inflow the wallet's balances don't explain, so that wallet is shown as a range.
- **Projections.** December monthly figures assume the 3-day pace continued.

**Labels describe trading behaviour seen on-chain.** They are not claims about who controls a wallet or about anyone's
intent. Nothing here is financial advice.

## Sources

- **Transactions:** Solana mainnet transactions, retrieved through Helius RPC and the public Solana RPC.
- **SOL/USD:** Binance daily closes.

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA`).
