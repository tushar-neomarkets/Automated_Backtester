"""
Signal-based backtesting engine.

Complements the portfolio-based backtester (``backtest.engine``) with a
trade-driven, minute-by-minute execution model.

Quick start::

    from backtest.signal_bt.config import SignalBacktestConfig, SignalStrategyParams
    from backtest.signal_bt.signal_loader import SignalLoader
    from backtest.signal_bt.data_fetcher import SignalDataFetcher
    from backtest.signal_bt.engine import SignalEngine
    from backtest.execution.costs import FlatBPS

    cfg = SignalBacktestConfig(...)
    params = SignalStrategyParams(...)
    loader = SignalLoader(cfg)
    signals = loader.load_csv("my_signals.csv")
    signals = loader.apply_execution_delay(signals, cfg.execution_delay_minutes)

    engine = SignalEngine(cfg, params, signals, SignalDataFetcher(cfg))
    results = engine.run()
"""
