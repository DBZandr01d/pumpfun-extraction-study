# Data dictionary

SOL amounts are in SOL unless a column says lamports (1 SOL = 10⁹ lamports). Token amounts are raw units: every pump.fun
coin has 10¹⁵ (1 billion tokens × 10⁶).

## data/sample/launches.csv
| Column | Meaning |
|---|---|
| mint | the coin's mint address |
| create_time_utc, month, create_slot | when the coin was created |
| creator | the creator address recorded by the program |
| weight | coins created that month ÷ sampled coins with a record that month (the scaling factor) |
| tape_status | `succeeded` = landed transactions only; `any` = failed ones recorded too (2% random subset) |
| has_rows | false when the coin had no trade at all in 17 minutes (counts as zero) |
| reached_pumpswap_in_17m, pool_rows | whether and how much it traded on the PumpSwap pool |
| guard_flagged | pool rows dropped after a fake price jump (decoding artifact) |

## data/sample/positions.parquet (one row per coin × wallet)
| Column | Meaning |
|---|---|
| sol_in / sol_out | SOL spent on buys / received from sells, curve or pool fees included |
| fee_paid | curve and pool fees (protocol + creator + pool) |
| prio, basefee | priority fees and 5,000-lamport base fees, once per transaction |
| tip_clean, tip_raw | tips as used (cleaned / modelled) and the raw decoded column |
| tok_in, tok_out, resid, unbought_tok | tokens bought, sold, still held, and sold without having been bought |
| realized | sol_out − sol_in − prio − basefee − tip_clean |
| liq_joint | value of tokens still held at +17 min (see README) |
| **net** | realized + liq_joint: the figure used everywhere |
| net_alone_valuation, net_unguarded_alone | earlier valuations kept for comparison (each position valued alone; no pool guard) |
| n_buys, n_sells, n_amm | trade counts (n_amm = on the pool) |
| first_buy_slot, dt_slots, hold_slots | entry slot, slots after creation, slots from first buy to first sell |
| in_create_slot | the first buy landed in the coin's creation slot |
| roundtrip_1slot | bought and fully sold within one slot |
| is_creator | the wallet is the coin's creator |

## data/sample/operators.csv.gz, operator_summary.parquet, operator_links.csv.gz
`operators`: wallet → operator id and type. `operator_summary`: per operator, its footprint (medians over its positions)
and scaled totals (`scaled_*`: sums of position values × weight). `operator_links`: the links used to group wallets
(`kind`: F1 fee payer, F2 funder, S1 token sweep, S2 SOL sweep, B co-firing fingerprint).
`excluded_relayers_and_hubs.json`: fee payers and shared accounts that were not allowed to link wallets.

Types: `creator_linked_bundler`, `arb`, `sniper`, `copy_trader`, `momentum_scalper` (these four = bots), `other`,
`small_unlabelled` (fewer than 5 sampled coins).

## data/census/wallets.parquet
Per wallet over the census days: positions, net (realized + held tokens valued jointly), realized, sol_spent, cost
(priority + tips + base fees), type, median entry (`dt_p50`, slots) and hold (`hold_p50`), coins per day, win rate,
footprint shares, rank by net, `net_per_30d`. `segments.json` gives the covered time spans (Unix seconds).

## data/december/transactions.parquet
One row per landed transaction of a named wallet: `sig` (transaction signature), `wallet`, `block_time`, `slot`,
`fee` (lamports), `wallet_is_fee_payer`, `sol_change_lamports` and `wsol_change_lamports` (the wallet's balance changes),
`token_changes` (JSON, mint → raw change), `n_tok`, `programs` (DEX programs touched).

`named_wallets_summary.csv`: per wallet, the sample (`h115_*`), census (`census_*`) and December (`dec_*`) figures.
Its `group` column: P = named in the post, R = named in a reply, O = bot examined in an earlier study, F-… = related bot
found in those studies.
