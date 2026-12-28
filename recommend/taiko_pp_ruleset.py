import osu_utils
from recommend.std_pp_ruleset import STDPP


class TaikoPP(STDPP):
    """
    PP ruleset for osu!taiko.

    Like osu!standard, taiko recall/rank uses the HD/HR/DT mod bitmask and
    max-PP normalized ALS predictions, so the std ruleset is reused directly.
    """

    def map_mod(self, mod):
        mod = str(mod)
        if mod not in osu_utils.TAIKO_MODS:
            raise ValueError(f"Unsupported taiko mod key: {mod}")
        return mod
