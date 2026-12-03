"""Risk coverage matrix (08 §1): test layers x library areas, generated from the test sources.

Each test file is classified by hand into the layers of 08 §1 (``FILE_LAYERS``); the library areas it exercises are
read from its imports (``toporlogy.<area>``). A cell counts the test files (and test functions) of that layer that
import that area. It is a map of where tests exist, not a measure of success: a parametrised test counts once, an
empty cell is an untested pair, and a full cell says nothing about the strength of its checks
(``tests/toporlogy/test_catalog_ledger.py::test_every_test_file_is_classified`` keeps the map complete).

    python tests/toporlogy/_vv_layers.py --write          # docs/vv_risk_kapsam.md
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "docs" / "vv_risk_kapsam.md"

LAYERS = {
    "U": "unit / property",
    "MP": "material point",
    "EL": "element patch / quadrature",
    "AS": "assembly / BC / reactions",
    "AN": "analytical / MMS",
    "IS": "independent solver / implementation",
    "OG": "optimization / KKT / gradient",
    "E2E": "end-to-end geometry",
    "IC": "integration / compatibility",
    "PF": "performance",
}
AREAS = ("core", "geometry", "boundary", "design", "fem", "solvers", "optimization", "optimizers", "configuration",
         "execution", "post", "references")

FILE_LAYERS: dict[str, tuple[str, ...]] = {
    "test_speedups.py": ("IS", "OG", "PF"),
    "test_aggregates.py": ("U", "OG"), "test_api_surface.py": ("IC",), "test_architecture.py": ("IC",),
    "test_baseline.py": ("IC",), "test_baseline_policy.py": ("IC",), "test_bc.py": ("AS",),
    "test_benchmark.py": ("OG",), "test_buckling.py": ("EL", "AN", "OG"), "test_buckling_physics.py": ("AN", "OG"),
    "test_catalog.py": ("IC",), "test_catalog_ledger.py": ("IC",), "test_cli.py": ("IC",),
    "test_closed_forms.py": ("U", "AN"), "test_compatibility.py": ("IC",), "test_compose.py": ("U", "OG"),
    "test_config.py": ("IC",), "test_connectivity.py": ("U", "OG", "E2E"), "test_core.py": ("U", "EL", "AS"),
    "test_deriving_methods.py": ("OG", "IC"), "test_element_orientation.py": ("MP", "EL", "OG", "E2E"),
    "test_fault_injection.py": ("IC",), "test_fem_mms.py": ("AN",), "test_fem_mms_extended.py": ("AN",),
    "test_frame_invariance.py": ("U", "MP"), "test_fs2019_column.py": ("AN", "IS"), "test_gcmma.py": ("OG",),
    "test_geometry.py": ("U", "E2E"), "test_gmg.py": ("IS", "OG", "PF"), "test_gradients.py": ("OG",),
    "test_heat.py": ("EL", "AN", "OG"), "test_independent_buckling.py": ("IS",),
    "test_independent_matrices.py": ("IS", "EL"), "test_independent_stress.py": ("IS", "MP"),
    "test_independent_vv.py": ("IS", "AN"), "test_invariants.py": ("U",), "test_kinematic_contract.py": ("AS",),
    "test_kkt_estimate.py": ("OG",), "test_lengthscale.py": ("U", "OG"), "test_manufacturing.py": ("U", "OG"),
    "test_material.py": ("MP", "EL"), "test_material_config.py": ("MP", "IC"), "test_mechanisms.py": ("AS",),
    "test_merged_physics.py": ("IC",), "test_method_components.py": ("IC",), "test_mma.py": ("OG",),
    "test_modal.py": ("EL", "AN", "OG"), "test_multi_material.py": ("MP", "AN", "OG"),
    "test_material_design.py": ("U", "MP", "AS", "AN", "IS", "OG", "IC"),
    "test_phase_angle.py": ("OG", "IC"),
    "test_nonlinear.py": ("MP", "AN", "OG"), "test_nonlinear_orientation.py": ("MP", "OG"),
    "test_constitutive.py": ("U", "MP", "AN"), "test_nonlinear_solvers.py": ("MP", "AN", "IS", "OG", "AS"),
    "test_onebody.py": ("OG", "E2E"), "test_ordering.py": ("AS", "PF"), "test_pde_filter.py": ("U", "OG"),
    "test_post_cantilever.py": ("E2E",), "test_post_checks.py": ("E2E",), "test_post_pipeline.py": ("E2E",),
    "test_post_sdf.py": ("U", "E2E"), "test_post_verify.py": ("EL", "E2E"), "test_published_values.py": ("IS", "AN"),
    "test_registry_features.py": ("IC",), "test_regression.py": ("IS", "OG"), "test_research_examples.py": ("IC",),
    "test_residual.py": ("AS",), "test_result_contract.py": ("IC", "OG"), "test_robust.py": ("OG",),
    "test_sdf_contract.py": ("E2E",), "test_simpl.py": ("OG",), "test_skfem_crosscheck.py": ("IS", "EL"),
    "test_mesh_elements.py": ("U", "EL"), "test_mesh_assembly.py": ("EL", "AS"),
    "test_mesh_verification.py": ("IS", "AN"), "test_mesh_locking.py": ("AN", "IS"),
    "test_strength.py": ("MP",), "test_stress.py": ("AN", "OG"), "test_study_options.py": ("IC",),
    "test_sweep_connectivity.py": ("E2E",), "test_sweep_post.py": ("E2E",), "test_symmetric_ties.py": ("E2E",),
    "test_symmetry.py": ("U", "E2E"), "test_t10_convergence.py": ("AN", "E2E"), "test_taylor_remainder.py": ("OG",),
    "test_timoshenko_cantilever.py": ("AN",), "test_anisotropy.py": ("U", "MP"), "test_linear_elastic.py": ("U", "MP"),
    "test_tensor.py": ("U",), "test_stress_recovery.py": ("EL", "AN"), "test_stress_singularity.py": ("AN",),
    "test_stress_lbracket.py": ("OG", "E2E"),
    "test_stress_zero_density.py": ("U", "OG"),
    "test_stress_regions.py": ("U", "OG", "IC"), "test_readme_limitations.py": ("IC",),
    "test_imperfection.py": ("AN", "OG"),
    "test_transient_checkpoint.py": ("OG", "PF", "IC"),
    "test_usability.py": ("U", "OG", "IC"),
    "test_follower.py": ("U", "AN", "OG", "IC"),
    "test_angle3d.py": ("U", "MP", "AN", "OG", "IC"),
    "test_step_export.py": ("U", "IS", "E2E", "IC"),
    "test_hyperelastic.py": ("U", "MP", "AN", "IS"),
    "test_cyclic_plasticity.py": ("U", "MP", "AS", "AN", "IS"),
    "test_damage.py": ("U", "MP", "AS", "AN"),
    "test_cohesive.py": ("U", "MP", "AS", "AN"),
    "test_fatigue.py": ("U", "AN", "IS"),
    "test_larc04.py": ("U", "MP", "AN", "IS"),
    "test_finite_perzyna.py": ("U", "MP", "AN", "IS", "AS"),
    "test_finite_plasticity.py": ("U", "MP", "AN", "IS"),
    "test_finite_viscoelastic.py": ("U", "MP", "AN", "IS", "EL"),
    "test_phase_field.py": ("U", "MP", "EL", "AS", "AN"),
    "test_interface.py": ("U", "EL", "AS", "AN"),
    "test_dcb.py": ("EL", "AS", "AN"),
    "test_dcb_separation.py": ("EL", "AS", "AN"),
    "test_jintegral.py": ("EL", "AS", "AN"),
    "test_contact.py": ("EL", "AS", "AN"),
    "test_enf_tie.py": ("MP", "EL", "AS", "AN"),
    "test_mmb.py": ("EL", "AS", "AN"),
    "test_friction.py": ("EL", "AS", "AN"),
    "test_gtn.py": ("MP", "AN", "IS"),
    "test_finite_gtn.py": ("MP", "AN", "IS", "AS"),
    "test_gtn_nucleation_coalescence.py": ("MP", "AN", "IS"),
    "test_finite_gtn_nucleation_coalescence.py": ("MP", "AN", "IS"),
    "test_fea_gtn.py": ("MP", "EL", "AS", "AN"),
    "test_gtn_search.py": ("MP", "IS"),
    "test_fea_finite_history.py": ("MP", "EL", "AS", "AN"),
    "test_vtu.py": ("U", "IC"),
    "test_units.py": ("U", "IC"),
    "test_material_catalog.py": ("MP", "IC"),
    "test_homogenization.py": ("AN", "OG"),
    "test_periodic_filter.py": ("U", "OG"),
    "test_real_density.py": ("U", "OG"), "test_plastic_sensitivity.py": ("MP", "OG", "IC"),
    "test_start_design.py": ("U", "IC"),
    "test_thermoelastic_study.py": ("AN", "OG", "IC"),
    "test_plate.py": ("U", "AN", "OG"),
    "test_shell.py": ("U", "AN", "OG"),
    "test_shell_study.py": ("OG", "IC"),
    "test_mesh_topology.py": ("EL", "OG"),
    "test_grid_refusals.py": ("U", "IC"),
    "test_mesh_yaml.py": ("IC", "OG"),
    "test_mesh_yaml_ext.py": ("EL", "AN", "IS", "IC", "OG"),
    "test_mesh_yaml_comb.py": ("AS", "IC", "OG"),
    "test_shell_drilling.py": ("AN", "OG"),
    "test_shell_reference.py": ("IS", "AN"),
    "test_shell_yaml.py": ("IC", "OG"),
    "test_shell_yaml_ext.py": ("EL", "AN", "IS", "IC", "OG"),
    "test_shell_yaml_comb.py": ("AS", "IC", "OG"),
    "test_thermoelastic.py": ("AN", "AS", "OG"),
    "test_bifurcation.py": ("U", "AN", "IS"),
    "test_mass_properties.py": ("U", "AN", "OG"),
    "test_implicit.py": ("U", "OG"),
    "test_mode_tracking.py": ("U", "AN"),
    "test_sweep_resume.py": ("IC",),
    "test_tsai_wu_admissibility.py": ("MP",),
    "test_auxetic_cell.py": ("OG", "E2E"),
    "test_laminate.py": ("U", "MP", "AN"),
    "test_uq.py": ("U", "AN", "OG"),
    "test_pareto.py": ("AN", "OG"),
    "test_identification.py": ("MP", "OG"),
    "test_rom.py": ("IS", "AN"),
    "test_surrogate.py": ("U", "AN"),
    "test_acquisition.py": ("U", "AN", "OG"),
    "test_exploration.py": ("AN", "OG"),
    "test_exploration_runs.py": ("OG", "IC"),
    "test_design_space.py": ("U",),
    "test_history_matching.py": ("U", "AN"),
    "test_kesif_kaynakca.py": ("IC",),
    "test_transient_heat.py": ("AN", "OG"),
    "test_newmark.py": ("AN", "OG"),
    "test_transient_study.py": ("AN", "IS", "OG", "IC"),
    "test_buckling_geometry.py": ("U", "AN", "IS", "OG", "E2E"),
    "test_model_epoch.py": ("OG", "IC"),
    "test_checkpoint.py": ("OG", "IC"),
    "test_yaml_research_responses.py": ("OG", "IC"),
    "test_cli_threads.py": ("IC", "PF"),
    # Foundations II (docs/foundations)
    "test_material_contract.py": ("U", "MP", "IC"),
    "test_poisson_convention.py": ("U", "AN", "OG", "IC"),
    "test_solver_diagnostics.py": ("U", "AN", "IS"),
    "test_history_fem.py": ("MP", "AS", "AN", "IS"),
    "test_properties.py": ("U", "MP", "AN"),
    "test_viscoplastic.py": ("U", "MP", "AN"),
    "test_spectral.py": ("U", "AN", "IS"),
    "test_moduli_foundations.py": ("U", "AN"),
    "test_creep.py": ("U", "MP", "AN"),
    "test_viscoelastic.py": ("U", "MP", "AN"),
    "test_cure.py": ("U", "MP", "AN"),
    "test_viscoelastic_topology.py": ("MP", "AN", "IS", "OG"),
    "test_viscoelastic_robust.py": ("OG", "E2E"),
    "test_material_identification.py": ("U", "MP", "OG"),
    "test_tensor_cofactor.py": ("U", "AN", "IS"),
    "test_history_physical.py": ("MP", "AS", "IS"),
    "test_viscoelastic_uncertain.py": ("OG", "AN", "E2E"),
    "test_kkt_stop.py": ("OG", "IC"),
    "test_viscoelastic_minmax_switch.py": ("OG", "E2E"),
    "test_nonlinear_foundations.py": ("MP", "EL", "AN", "IS"),
    "test_foundations_examples.py": ("IC",),
    "test_mixed_kg.py": ("EL", "AS", "AN", "IS"),
    "test_adaptivity.py": ("EL", "AN", "IS"),
    "test_creep_topology.py": ("MP", "AN", "IS", "OG"),
    "test_material_cards.py": ("U", "MP", "IC"),
    "test_checkpoint_adjoint.py": ("OG", "PF"),
    "test_mesh_foundations.py": ("U", "EL", "AS", "IS"),
    "test_history_yaml.py": ("IC", "E2E", "OG"),
    "test_cure_slab.py": ("MP", "AS", "AN", "IS"),
    "test_fem_rates_investigation.py": ("EL", "AN"),
    "test_curved_t10_degree.py": ("EL", "AN"),
    "test_viscoelastic_temperature.py": ("MP", "AN", "IS", "OG"),
    "test_creep_temperature.py": ("MP", "AN", "IS", "OG"),
    "test_thermoplastic.py": ("U", "MP", "AN"),
    "test_fractional.py": ("U", "MP", "AN", "IS"),
    "test_history_time_convergence.py": ("AS", "AN"),
    "test_multistart.py": ("OG", "IC"),
    "test_creep_plasticity.py": ("U", "MP", "AN"),
    "test_adiabatic.py": ("U", "MP", "AN"),
    "test_history_more_models.py": ("MP", "AS", "IS"),
    "test_history_yaml_temperature.py": ("IC", "OG"),
    "test_saddle.py": ("U", "AN", "IS"),
    "test_spectral_second.py": ("U", "AN", "IS"),
    "test_creep_constraint.py": ("OG", "MP", "IS"),
    "test_elastic_conditioning.py": ("U", "AN", "IS"),
    "test_nonlinear_heat.py": ("EL", "AS", "AN"),
    "test_newton_shared.py": ("AS", "IC"),
    "test_eigen.py": ("AN", "IS"),
    "test_fem_assembly_constraints.py": ("EL", "AS", "AN", "IS"),
    "test_mesh_homogenization.py": ("AS", "AN", "IS", "OG"),
    "test_mesh_bounds.py": ("AS", "AN", "IS"),
    "test_cell_topology.py": ("OG", "AN"),
    "test_cell_projection.py": ("OG", "AN"),
    "test_cell_auxetic.py": ("OG", "AN"),
    "test_cell_auxetic_stress.py": ("OG", "AN"),
    "test_cell_auxetic_bounded.py": ("OG", "AN"),
    "test_viscoelastic_aniso.py": ("U", "MP", "AN", "IS"),
    "test_continuation_singular.py": ("AN", "IS"),
    "test_locate_zero.py": ("AN",),
    "test_micromechanics.py": ("U", "AN", "IS"),
}


def areas_of(path: Path) -> set[str]:
    """Library areas a test file imports (``toporlogy.<area>``; ``import toporlogy`` alone counts for none)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        for n in names:
            parts = n.split(".")
            if parts[0] == "toporlogy" and len(parts) > 1 and parts[1] in AREAS:
                out.add(parts[1])
    return out


def n_tests(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))


def matrix() -> dict[str, dict[str, tuple[int, int]]]:
    """layer -> area -> (test files, test functions)."""
    m = {lay: {a: (0, 0) for a in AREAS} for lay in LAYERS}
    for p in sorted(HERE.glob("test_*.py")):
        layers = FILE_LAYERS[p.name]
        k = n_tests(p)
        for a in areas_of(p):
            for lay in layers:
                f, t = m[lay][a]
                m[lay][a] = (f + 1, t + k)
    return m


def render() -> str:
    m = matrix()
    L = ["# Risk kapsam matrisi: test katmanı × kütüphane alanı (üretilmiş dosya)", "",
         "Kaynak: `tests/toporlogy/_vv_layers.py` (dosya → katman sınıflaması elle, dosya → alan içe aktarmalardan). "
         "Yeniden üretim: `python tests/toporlogy/_vv_layers.py --write`. Hücre: o katmandaki ve o alanı içe aktaran "
         "test dosyası sayısı / test fonksiyonu sayısı. Bu bir harita, başarı ölçütü değil: parametreli test bir "
         "sayılır, dolu hücre denetimin gücünü söylemez, boş hücre (—) o çiftte test olmadığını söyler.", "",
         "| Katman | " + " | ".join(AREAS) + " |", "|:---|" + "---:|" * len(AREAS)]
    for lay, name in LAYERS.items():
        cells = [f"{f}/{t}" if f else "—" for f, t in (m[lay][a] for a in AREAS)]
        L.append(f"| {lay} {name} | " + " | ".join(cells) + " |")
    L += ["", "Boş hücreler (açık risk adayı; her biri bir risk değildir, örn. `references` için çoğu katman anlamsız):",
          ""]
    for lay, name in LAYERS.items():
        empty = [a for a in AREAS if not m[lay][a][0]]
        if empty:
            L.append(f"- **{lay}** ({name}): {', '.join(empty)}")
    L += ["", "Katman sınıflaması (dosya → katmanlar):", ""]
    for f, lays in sorted(FILE_LAYERS.items()):
        L.append(f"- `{f}`: {', '.join(lays)}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if "--write" not in sys.argv:
        sys.exit(f"usage: python {Path(__file__).name} --write")
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
