"""Smoke test of the realised-niche scripts on the real inputs of this machine, with stand-in sample models.

Builds a work directory with a stand-in `best` model (the taxonomic predictions plus noise) and random applicability classes, then runs the niche
scripts through tests/harness.py (a hand-made `snakemake` object) and checks that every output exists. The numbers are NOT results.

  .pixi/envs/tables/bin/python tests/smoke_niche.py analysis [workdir]   # samples -> niches -> uncertainty -> calibration -> validation -> enrichment
  .pixi/envs/plots/bin/python  tests/smoke_niche.py figures  [workdir]   # all niche figures and tables from the analysis outputs
"""
import os
import sys

import numpy as np
import polars as pl
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from harness import run_script  # noqa: E402

stage = sys.argv[1] if len(sys.argv) > 1 else "analysis"
W = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("TMPDIR", "/tmp"), "niche_smoke")
os.makedirs(W, exist_ok=True)
CFG = yaml.safe_load(open(os.path.join(ROOT, "downstream_analysis", "config.yaml")))["downstream_analysis"]
NC = CFG["niche"]
NC["uncertainty"]["n_boot"] = 20
NC["validation"].update(split_repeats=3, z_check_species=150, z_check_boot=30)
D = os.path.join(ROOT, "downstream_analysis")
MT = os.path.join(ROOT, "model_training")
DW = os.path.join(ROOT, "data_wrangling")
META = os.path.join(MT, "data", "metadata", "fully_wrangled_metadata.csv")
LOBO = os.path.join(MT, "metrics", "logo", "predictions", "rank_relabund", "genus~temp~rf~bioproject~logo_predictions.csv")
OGT = os.path.join(MT, "results", "ogt", "evaluation", "genome_spot_nucleotide~")
P = lambda n: os.path.join(W, n)       # noqa: E731
MODULES = "variant_summary variant_agreement model_agreement_phylum threshold_sensitivity reliability reliability_by_n z_check uncertainty_components range_coverage shrinkage_samples shrinkage_species".split()


def check(*names):
    missing = [n for n in names if not os.path.exists(P(n))]
    assert not missing, f"missing outputs: {missing}"
    print("ok:", ", ".join(names))


def analysis():
    tax = pl.read_csv(os.path.join(D, "results", "predictions", "rank_relabund", "genus~temp~rf.csv"))
    rng = np.random.default_rng(0)
    tax.write_csv(P("pred_alt.csv"))
    tax.with_columns(pl.when(pl.col("real_or_pred") == "pred").then(pl.col("value") + pl.Series(rng.normal(0, 1.5, tax.height))).otherwise(pl.col("value")).alias("value")
                     ).write_csv(P("pred_best.csv"))
    pl.DataFrame({"acc": tax["acc"], "labelled": tax["real_or_pred"] == "real", "domain_class": rng.choice(["confident", "borderline", "low", "out_of_domain"], tax.height, p=[.3, .2, .4, .1])}).write_csv(P("applicability.csv"))
    run_script("niche_samples.py", input=dict(pred_best=P("pred_best.csv"), pred_alt=P("pred_alt.csv"), applicability=P("applicability.csv"), metadata=META),
               output=dict(samples=P("samples.csv"), funnel=P("sample_funnel.csv"), models=P("models.csv")),
               params=dict(cfg=NC, variable="temp", specs=dict(best=dict(feature_type="stand-in", sub_type="best", target="temp", model="rf", group="genome"), alt=dict(feature_type="rank_relabund", sub_type="genus", target="temp", model="rf", group="taxonomy"))), wildcards=dict(variable="temp"))
    check("samples.csv", "sample_funnel.csv", "models.csv")
    rel = os.path.join(DW, "data", "filtered_relabund_spp.csv")
    run_script("realised_niche.py", input=dict(samples=P("samples.csv"), relabund=rel, species_map=os.path.join(DW, "data", "globdb", "globdb_species_map.csv"),
                                               ogt=os.path.join(MT, "results", "ogt", "predictions", "genome_spot_nucleotide.csv"),
                                               metrics_ogt=OGT + "ogt_metrics.csv", metrics_tmin=OGT + "tmin_metrics.csv", metrics_tmax=OGT + "tmax_metrics.csv"),
               output=dict(niche=P("species_niche.csv"), variants=P("variants.csv")), params=dict(cfg=NC, variable="temp", fundamental=True), wildcards=dict(variable="temp"))
    check("species_niche.csv", "variants.csv")
    run_script("niche_uncertainty.py", input=dict(samples=P("samples.csv"), niche=P("species_niche.csv"), relabund=rel, lobo_best=LOBO, lobo_alt=LOBO),
               output=dict(intervals=P("intervals.csv")), params=dict(cfg=NC), wildcards=dict(variable="temp"), threads=4)
    check("intervals.csv")
    run_script("niche_calibration.py", input=dict(niche=P("species_niche.csv"), intervals=P("intervals.csv")),
               output=dict(calls=P("calls.csv"), models=P("calibration_models.csv"), fit=P("calibration_fit.csv"), phylum_offsets=P("offsets_phylum.csv"),
                           points=P("calibration_points.csv"), comparison=P("call_comparison.csv"), sensitivity=P("call_sensitivity.csv")), params=dict(cfg=NC), wildcards=dict(variable="temp"))
    check("calls.csv", "calibration_models.csv", "calibration_fit.csv", "offsets_phylum.csv", "calibration_points.csv", "call_comparison.csv", "call_sensitivity.csv")
    run_script("niche_validation.py", input=dict(niche=P("species_niche.csv"), variants=P("variants.csv"), samples=P("samples.csv"), relabund=rel, lobo_best=LOBO),
               output={n: P(n + ".csv") for n in MODULES}, params=dict(cfg=NC, fundamental=True), wildcards=dict(variable="temp"))
    check(*[n + ".csv" for n in MODULES])
    run_script("niche_enrichment.py", input=dict(calls=P("calls.csv"), species_map=os.path.join(DW, "data", "globdb", "globdb_species_map.csv"),
                                                 traits=os.path.join(DW, "outputs", "features", "species", "genome_spot.csv")),
               output=dict(enrichment=P("enrichment.csv"), traits=P("trait_associations.csv")), params=dict(cfg=NC), wildcards=dict(variable="temp"))
    check("enrichment.csv", "trait_associations.csv")
    # a variable without a genome-based niche (oxygen / pH) skips the fundamental parts
    # regression dilution (cross-validated OGT predictions) and the degenerate-prediction diagnostic
    run_script("niche_regression_dilution.py", input=dict(calls=P("calls.csv"), species_map=os.path.join(DW, "data", "globdb", "globdb_species_map.csv"),
                                                          ogt_predictions=OGT + "ogt_predictions.csv"),
               output=dict(dilution=P("regression_dilution.csv"), points=P("regression_dilution_points.csv")), params=dict(cfg=NC))
    check("regression_dilution.csv", "regression_dilution_points.csv")
    open(P("models_diag.csv"), "w").write("slot,feature_type,sub_type,target,model,group\nbest,stand-in,best,temp,rf,genome\nalt,rank_relabund,genus,temp,rf,taxonomy\n")
    run_script("niche_degenerate_diagnostic.py", input=dict(samples=P("samples.csv"), models=P("models_diag.csv"), relabund=rel),
               output=dict(diagnostic=P("degenerate_diagnostic.csv")),
               params=dict(cfg=NC, feature_pattern=os.path.join(DW, "outputs", "features", "sample", "{feature_type}", "{sub_type}.csv"),
                           train_pattern=os.path.join(MT, "data", "selected_features", "train", "{feature_type}", "{sub_type}~{target}.csv")))
    check("degenerate_diagnostic.csv")
    os.makedirs(P("nofund"), exist_ok=True)
    run_script("realised_niche.py", input=dict(samples=P("samples.csv"), relabund=rel, species_map=[], ogt=[], metrics_ogt=[], metrics_tmin=[], metrics_tmax=[]),
               output=dict(niche=P("nofund/species_niche.csv"), variants=P("nofund/variants.csv")), params=dict(cfg=NC, variable="oxy", fundamental=False), wildcards=dict(variable="oxy"))
    check("nofund/species_niche.csv")


def figures():
    vis = CFG["visualization"]
    for st in ("print", "duotone"):
        style = os.path.join(D, vis["styles"][st]["style"])
        vp = {**{k: v for k, v in vis.items() if k != "styles"}, **vis["styles"][st]}
        pr = dict(style=style, vis=vp)
        os.makedirs(P("figs"), exist_ok=True)
        if not os.path.exists(P("scores_stub.csv")):      # stand-in model scores: real feature sets, random degenerate shares
            sc = pl.read_csv(os.path.join(D, "results", "model_selection", "tables", "model_scores.csv")).select("feature_type", "sub_type", "target")
            sc.with_columns(pl.Series("degenerate_share", np.random.default_rng(1).uniform(0, 0.05, sc.height))).write_csv(P("scores_stub.csv"))
        jobs = {
            "fig_niche": (dict(calls=P("calls.csv"), fit=P("calibration_fit.csv")), pr),
            "fig_niche_calibration": (dict(models=P("calibration_models.csv"), fit=P("calibration_fit.csv"), phylum_offsets=P("offsets_phylum.csv"),
                                           points=P("calibration_points.csv"), comparison=P("call_comparison.csv"), sensitivity=P("call_sensitivity.csv"),
                                           dilution=P("regression_dilution.csv"), dilution_points=P("regression_dilution_points.csv")), pr),
            "fig_niche_degenerate": (dict(scores=P("scores_stub.csv"), diagnostic=P("degenerate_diagnostic.csv")), dict(pr, degenerate=CFG["scoring"]["degenerate"], targets=["ph", "temp", "oxy"])),
            "fig_niche_filtering": (dict(funnel=P("sample_funnel.csv"), models=P("models.csv"), variant_summary=P("variant_summary.csv"), calls=P("calls.csv")), dict(pr, cfg=NC)),
            "fig_niche_uncertainty": (dict(calls=P("calls.csv"), components=P("uncertainty_components.csv"), z_check=P("z_check.csv")), pr),
            "fig_niche_reliability": (dict(reliability=P("reliability.csv"), reliability_by_n=P("reliability_by_n.csv"), threshold_sensitivity=P("threshold_sensitivity.csv")), pr),
            "fig_niche_breadth": (dict(calls=P("calls.csv")), pr),
            "fig_niche_enrichment": (dict(enrichment=P("enrichment.csv"), traits=P("trait_associations.csv")), pr),
        }
        for name, (inp, par) in jobs.items():
            out = P(f"figs/{name}_{st}.png")
            run_script(name + ".py", input=inp, output=dict(f=out), params=par)
            assert os.path.getsize(out) > 5000, out
        print("ok: figures", st)
    run_script("table_niche.py", input=dict(calls=P("calls.csv")), output=dict(a=P("t.csv")), params=dict(cfg=NC, stem=P("figs/niche_disagreements")))
    run_script("table_niche_calibration.py", input=dict(models=P("calibration_models.csv"), fit=P("calibration_fit.csv"), comparison=P("call_comparison.csv")),
               output=dict(a=P("t.csv")), params=dict(cfg=NC, stem=P("figs/niche_calibration")))
    run_script("table_niche_validation.py", input=dict(variant_summary=P("variant_summary.csv"), reliability=P("reliability.csv"), enrichment=P("enrichment.csv")),
               output=dict(a=P("t.csv")), params=dict(stem_variants=P("figs/niche_variants"), stem_enrichment=P("figs/niche_enrichment")))
    print("ok: tables")


{"analysis": analysis, "figures": figures}[stage]()
