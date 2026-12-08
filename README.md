# binance-alpha-radar (Phase 2 Connectivity Test)

Read-only connectivity verification for **Binance Alpha 100X Early Radar** on GitHub Actions (`ubuntu-latest`, US runner).

## Scope (Phase 2)
- Manual trigger only (`workflow_dispatch`), no scheduled cron yet.
- Zero API keys, zero WxPusher credentials, zero trading permissions.
- Tests 5 public data sources:
  1. **Binance Alpha**: Token List, Ticker, Klines (`5m`, `15m`, `1h`, `4h`)
  2. **Binance Web3**: Token Dynamic Info, Token Audit, Smart Money Trading Signal
  3. **GeckoTerminal**: Networks, Token Pools, Pool OHLCV (`5m`)
  4. **DexScreener**: Token Pairs, Search
  5. **GoPlus Security**: Token Security

## Grading Criteria
- **A**: Directly usable (HTTP 200, valid JSON & required fields)
- **B**: Usable with rate limits (HTTP 429/5xx transient) or partial/missing fields
- **C**: Blocked or unreachable in GitHub Actions US runner (e.g. HTTP 451 / 403 / network error)
- **D**: Endpoint exists, but valid parameter verification did not complete
