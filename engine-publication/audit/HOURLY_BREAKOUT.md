# Hourly breakout case study

The Strategy Prompt accepts a long entry above the previous completed UTC hour high, a stop at the observed entry-hour low, an exit before the next hour opens, and an explicit no-target instruction. Review the interpretation before running. Unsupported clauses require clarification.

On five-minute candles the scheduled exit fills at the last open of the hour (for example, 10:55 UTC). The entry-hour stop freezes the low observed through the decision close. Stops trigger on a completed close and execute at the next open. The final low of the entire entry hour would leak future prices.

## Reproduce

1. Install the project with `python -m pip install -e ".[dev]"`. Download the verified five-minute archives with `python -c "from audit.get_history import download; download(5)"`.
2. Start `python -m streamlit run import_app.py`, open Strategy Prompt, and paste “Buy when market is above prev one hour high exit before the next hour opens and stop loss the entry hour candle low and no target.”
3. Select BTCUSDT and five-minute candles. Use 10,000 USDT, 10 bps fees and 5 bps slippage per side. Run the backtest.
4. Under the critic experiment, compare the level condition with a fresh crossover. Each of three chronological evaluation windows starts flat. The experiment records both variants at three cost levels in SQLite, using the first 80% of the history. The subsequent 20% was already visible in the full-history journal, so independent confirmation requires new data.

## Recorded results

May through November 2025 yielded 2,010 closed trades, a 9.2537% win rate, a 0.07355 profit factor, and 21.8650 USDT ending equity. The experiment rejected the crossover. Across the three evaluation windows it reduced closed trades from 821 to 734. Base-cost profit factor fell from 0.0556 to 0.0531. At twice the costs, crossover profit factor was 0.00912. Each window had a fresh 10,000 USDT account.
