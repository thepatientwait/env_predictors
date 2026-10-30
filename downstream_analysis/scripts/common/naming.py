"""Labels, units, colours and sub_type parsing shared by all downstream scripts."""

FEATURE_LABELS = {
    "eggnog": "eggNOG",
    "genome_spot": "GenomeSPOT",
    "kegg": "KEGG",
    "nucleotide": "Nucleotide",
    "rank_relabund": "Taxonomic",
}

FEATURE_COLORS = {
    "eggnog": "#0072B2",
    "genome_spot": "#E69F00",
    "kegg": "#009E73",
    "nucleotide": "#CC79A7",
    "rank_relabund": "#D55E00",
}

TARGET_LABELS = {"ph": "pH", "oxy": "Oxygen", "temp": "Temperature"}
TARGET_UNITS = {"ph": "pH", "oxy": "\u00b5mol/kg", "temp": "\u00b0C"}
MODEL_LABELS = {"rf": "Random forest", "gb": "Gradient boosting", "ridge": "Ridge regression", "en": "Elastic net", "mlp": "Neural network (MLP)"}
MODEL_MARKERS = {"rf": "o", "gb": "v", "ridge": "s", "en": "D", "mlp": "^"}

FACTOR_LABELS = {
    "domain": "Domain",
    "organism": "Organism",
    "ecoregion": "Ecoregion",
    "bioproject": "Bioproject",
    "realm": "Realm",
    "season": "Season",
    "year": "Year",
}

# Okabe-Ito based, colour-blind safe
FACTOR_COLORS = {
    "domain": "#56B4E9",
    "organism": "#0072B2",
    "ecoregion": "#009E73",
    "bioproject": "#D55E00",
    "realm": "#CC79A7",
    "season": "#E69F00",
}
DOMAIN_COLORS = {"Marine": "#0072B2", "Ambiguous": "#009E73", "Terrestrial": "#8c564b"}
DOMAIN_ORDER = ["Marine", "Ambiguous", "Terrestrial"]
DOMAIN_NAMES = {"marine": "Marine", "both": "Ambiguous", "terrestrial": "Terrestrial"}

SCORE_COLORS = {"Train CV": "#999999", "Test": "#0072B2", "LOGO": "#E69F00", "Final": "#009E73"}


def split_sub_type(feature_type, sub_type, taxonomic_types=("rank_relabund",)):
    """Return (aggregate, weight) for '<aggregate>~<weight>' sub_types.

    Taxonomic feature sets use a rank as sub_type (e.g. 'genus') and have no
    aggregate / weight, so (None, None) is returned.
    """
    if feature_type in taxonomic_types or "~" not in sub_type:
        return None, None
    aggregate, weight = sub_type.split("~", 1)
    return aggregate, weight


def feature_label(feature_type, sub_type=None, taxonomic_types=("rank_relabund",)):
    base = FEATURE_LABELS.get(feature_type, feature_type.replace("_", " ").title())
    if sub_type is not None and feature_type in taxonomic_types:
        return f"{base} ({sub_type})"
    return base


def strategy_label(aggregate, weight):
    if aggregate is None or weight is None:
        return ""
    return f"{aggregate.replace('_', ' ')}, {weight.replace('_', ' ')}"

REAL_PRED_COLORS = {"Measured": "#0072B2", "Predicted": "#CC79A7"}
SOURCE_NAMES = {"real": "Measured", "pred": "Predicted"}
