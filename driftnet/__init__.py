def __getattr__(name):
    if name in ("DriftNet", "DriftNetConfig", "ScOT", "ScOTConfig"):
        from driftnet import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["DriftNet", "DriftNetConfig", "ScOT", "ScOTConfig"]
