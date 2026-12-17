#!/usr/bin/env python

"""
This is an attempt to recreate the first level of
Super Mario Bros for the NES.
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pygame as pg
from data.main import main


if __name__=='__main__':
    main()
    pg.quit()
    sys.exit()
