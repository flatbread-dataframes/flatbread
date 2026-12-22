"""
The tests run against the package defaults: the user and project config
files would change labels, formats and other settings the tests expect.
"""

from flatbread import DEFAULTS

DEFAULTS.read_files = False
