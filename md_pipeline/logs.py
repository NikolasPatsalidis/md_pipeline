"""Shared logger of md_pipeline (logs class, logger).

Part of the md_pipeline package (split from md_pipeline.py without changes)."""
import numpy as np
from matplotlib import pyplot as plt

from time import perf_counter
from scipy.optimize import minimize #,dual_annealing
from numba import jit,prange
from numba.experimental import jitclass
import os
import sys
import inspect
import logging
import coloredlogs

from scipy.integrate import simpson
from pytrr import GroTrrReader
from scipy.optimize import dual_annealing,differential_evolution
import pandas as pd

import matplotlib

#import lammpsreader

import pickle
import psutil
import os





class logs():
    """Configure and expose a module-wide logger.

    This small helper class sets up a ``logging.Logger`` instance with
    both file and stream handlers and applies colored output via
    ``coloredlogs``. The resulting logger is stored on the instance
    (``self.logger``) and a single shared instance is created at the
    module level (``logger``).

    The intention is that all other classes and functions in this
    module use the same configured logger.
    """
    def __init__(self):
        self.logger = self.get_logger()

    def get_logger(self):

        LOGGING_LEVEL = logging.CRITICAL  # global verbosity threshold

        logger = logging.getLogger(__name__)  # module-level logger
        logger.setLevel(LOGGING_LEVEL)
        logger.propagate = False
        logFormat = '%(asctime)s\n[ %(levelname)s ]\n[%(filename)s -> %(funcName)s() -> line %(lineno)s]\n%(message)s\n --------'
        formatter = logging.Formatter(logFormat)  # shared formatter for file/stream


        logger.handlers.clear()

        stream = logging.StreamHandler(stream=sys.stdout)  # stdout stream
        stream.setLevel(LOGGING_LEVEL)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

        fieldstyle = {'asctime': {'color': 'magenta'},
                      'levelname': {'bold': True, 'color': 'green'},
                      'filename':{'color':'green'},
                      'funcName':{'color':'green'},
                      'lineno':{'color':'green'}}

        levelstyles = {'critical': {'bold': True, 'color': 'red'},
                       'debug': {'color': 'blue'},
                       'error': {'color': 'red'},
                       'info': {'color':'cyan'},
                       'warning': {'color': 'yellow'}}

        coloredlogs.install(level=LOGGING_LEVEL,  # apply coloured formatting to logger
                            logger=logger,
                            fmt=logFormat,
                            datefmt='%H:%M:%S',
                            field_styles=fieldstyle,
                            level_styles=levelstyles)
        return logger

    def __del__(self):
        return


logobj = logs()
logger = logobj.logger
