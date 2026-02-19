"""
Signal-based backtesting engine.

    from signal_bt.config import SignalBacktestConfig, SignalStrategyParams
    from signal_bt.signal_loader import SignalLoader
    from signal_bt.data_fetcher import SignalDataFetcher
    from signal_bt.engine import SignalEngine
    from signal_bt.costs import FlatBPS

    cfg = SignalBacktestConfig(...)
    params = SignalStrategyParams(...)
    loader = SignalLoader(cfg)
    signals = loader.load_csv("my_signals.csv")
    signals = loader.apply_execution_delay(signals, cfg.execution_delay_minutes)

    engine = SignalEngine(cfg, params, signals, SignalDataFetcher(cfg))
    results = engine.run()
"""