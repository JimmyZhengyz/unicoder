"""Symmetric compatibility aliases for the pinned ChartMimic evaluator on Matplotlib 3.11 / pandas 3.1.

Apply (import and call install()) in BOTH the reference-script and generated-script execution
interpreters so that neither side is advantaged. Aliases: Legend.legendHandles, matplotlib.cm.get_cmap,
Axes.boxplot(labels=...), DataFrame.applymap.
"""


def install():
    import matplotlib.cm as cm
    import matplotlib.legend as mlegend
    import matplotlib.axes as maxes

    if not hasattr(mlegend.Legend, "legendHandles"):
        mlegend.Legend.legendHandles = property(lambda self: self.legend_handles)
    if not hasattr(cm, "get_cmap"):
        def get_cmap(name=None, lut=None, **kw):
            from matplotlib import pyplot as plt
            if "cmap" in kw:
                if name is not None:
                    raise TypeError("duplicate colormap argument")
                name = kw.pop("cmap")
            if kw:
                raise TypeError("unexpected keyword")
            return plt.get_cmap(name=name, lut=lut)
        cm.get_cmap = get_cmap
    _box = maxes.Axes.boxplot
    if not getattr(_box, "_unicoder_labels", False):
        def boxplot(self, *args, labels=None, **kw):
            if labels is not None and "tick_labels" not in kw:
                kw["tick_labels"] = labels
            return _box(self, *args, **kw)
        boxplot._unicoder_labels = True
        maxes.Axes.boxplot = boxplot
    try:
        import pandas as pd
        if not hasattr(pd.DataFrame, "applymap"):
            pd.DataFrame.applymap = lambda self, f, *a, **k: self.map(f, *a, **k)
    except ImportError:
        pass


if __name__ == "__main__":
    install()
    print("aliases installed")
