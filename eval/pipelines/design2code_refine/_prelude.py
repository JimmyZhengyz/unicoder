"""Shared imports and assets for the Design2Code refinement package."""
import collections, contextlib, copy, csv, datetime, hashlib, html, io, json, math, os, re, statistics as st, sys, time, types, unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"
geometry = (ASSETS / "geometry.js").read_text()
tone = (ASSETS / "tone.js").read_text()
merge_js = (ASSETS / "merge.js").read_text()
action = (ASSETS / "refine.js").read_text()
RETRY_TEMPLATE = (ASSETS / "retry_template.txt").read_text()


def H(b):
    return hashlib.sha256(b).hexdigest()


h = H
