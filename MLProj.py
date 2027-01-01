"""Old import name for `stratum.ml`, kept so saved models and exported scripts still load."""
import sys

from stratum import ml
from stratum.ml import base_model

sys.modules[__name__] = ml
sys.modules["MLProj.base_model"] = base_model  # the module saved models refer to
