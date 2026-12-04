# This Python file uses the following encoding: utf-8
'''
BabelBrain: Application for the planning and delivery of LIFU to be triggered from Brainsight
ABOUT:
    author        - Samuel Pichardo
    date          - July 16, 2022

Entry point only. The application lives in BabelBrainApp.py.

This file is deliberately minimal. With the 'spawn' start method (macOS, Windows,
and Linux here) every worker process re-runs the entry script: from source it is
re-imported as '__mp_main__', and in the frozen app the bootloader executes it
before freeze_support() dispatches the worker. When the whole GUI module was the
entry script, each compute worker (Step 1 mask, Step 2 field, Step 3 thermal and
its per-case children) imported PySide6, VTK, matplotlib, pandas... for ~4 s
before doing any work. Keep heavy imports out of this file.
'''
import sys

if __name__ == '__main__':
    import multiprocessing
    # Must run before importing the application: in a frozen 'spawn' child it
    # runs the worker target and exits here, so workers never load the GUI.
    multiprocessing.freeze_support()
    if sys.platform == 'linux':
        try:
            multiprocessing.set_start_method('spawn')
        except RuntimeError:
            pass

    import BabelBrainApp
    BabelBrainApp.main()

elif __name__ != '__mp_main__':
    # Imported as a module (Tests, dev_driver, tools): stand in for the
    # application module, so `from BabelBrain import BabelBrain`, attribute
    # access and monkeypatching all reach the real module. A source-mode spawn
    # child ('__mp_main__') skips this and stays light.
    if __package__:
        from . import BabelBrainApp as _app      # imported as BabelBrain.BabelBrain
    else:
        import BabelBrainApp as _app             # imported as top-level 'BabelBrain'
    sys.modules[__name__] = _app
