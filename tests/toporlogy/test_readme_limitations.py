"""The "Known limitations" of README.md against the code that makes them true.

Six bullets of that section stayed in the README after the features that lifted them were merged (branch switching,
J2 sensitivities, transient Study physics, several phases with the angle block, mesh and shell YAML, the plate). The
tests below tie each limitation that the code can decide to the catalog entry, registry name or refusal behind it:

* when the code lifts a limitation, its test fails and names the README sentence to change;
* when the sentence is removed or reworded, its test fails and asks for the pair to be removed or reworded with it.

A limitation the code cannot decide (a missing benchmark, an unread paper) has no pair here.
"""
from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from pathlib import Path

import pytest

import toporlogy.solvers.continuation as continuation
from toporlogy.configuration import catalog
from toporlogy.configuration.post_steps import export_step
from toporlogy.configuration.registry import REGISTRY

README = Path(__file__).resolve().parents[2] / "README.md"


def _limitations() -> str:
    """The "Known limitations" section of README.md with every whitespace run read as one space."""
    text = README.read_text(encoding="utf-8")
    section = text.split("## Known limitations", 1)[1].split("\n## ", 1)[0]
    return " ".join(section.split())


def _rule(rule_id: str) -> str:
    return next(r.status for r in catalog.RULES if r.id == rule_id)


def _supported_physics(response: str) -> set[str]:
    return {p for p, cell in catalog.RESPONSE_MATRIX[response].items() if cell.status == catalog.SUPPORTED}


def _export_refuses(fmt: str) -> bool:
    try:
        export_step(None, formats=(fmt,))   # type: ignore[arg-type] -- the format check runs before ctx is read
    except ValueError as e:
        return "formats" in str(e)
    return False


def _step_refuses_cavity() -> bool:
    import tempfile

    import numpy as np

    from toporlogy.post import write_step
    from toporlogy.post.export import voxel_surface
    m = np.ones((3, 3, 3), bool)
    m[1, 1, 1] = False
    with tempfile.TemporaryDirectory() as tmp:
        try:
            write_step(Path(tmp) / "cavity.step", *voxel_surface(m))
        except ValueError as e:
            return "volume" in str(e)
    return False


def _continuation_refuses_follower() -> bool:
    import numpy as np

    from toporlogy.boundary import SurfaceNodes
    from toporlogy.core.domain import Domain
    from toporlogy.boundary.loads import follower_pressure
    from toporlogy.fem.nonlinear import NonlinearElasticity
    d = Domain((3, 2), h=1.0)
    ph = NonlinearElasticity(d, [0, 1, 6, 7], follower=(follower_pressure(d, SurfaceNodes(), 0.01),))
    try:
        ph.continuation_problem(np.ones(ph.n_elements), np.zeros(d.ndof))
    except ValueError as e:
        return "follower" in str(e)
    return False


# (sentence in the README section, what must hold in the code while the sentence stays)
PAIRS: list[tuple[str, Callable[[], bool]]] = [
    ("the frame about the fibre is not designed (rule `angle_3d_symmetry`)",
     lambda: _rule("angle_3d_symmetry") == catalog.UNSUPPORTED),
    ("`density: false` is refused (rule `angle_phases_no_density`)",
     lambda: _rule("angle_phases_no_density") == catalog.UNSUPPORTED),
    ("The multigrid solver takes one D only", lambda: _rule("gmg_material_field") == catalog.UNSUPPORTED),
    ("Stress, buckling, modal, robust, connectivity, manufacturing ties and the geometry post steps refuse several "
     "phases", lambda: _rule("phases_responses") == catalog.UNSUPPORTED),
    ("Plain `Elasticity` only.", lambda: _supported_physics("buckling") == {"elasticity"}),
    ("`PlasticDissipation` has no YAML entry",
     lambda: not any("plastic" in n or "dissipation" in n for n in REGISTRY.names("response"))),
    ("No contact.", lambda: not any("contact" in n for n in REGISTRY.names("load"))),
    ("they are not in path following (`continuation_problem` refuses them)", _continuation_refuses_follower),
    ("IGES or a STEP of smooth (NURBS) surfaces", lambda: _export_refuses("iges")),
    ("refuses a part with an inner cavity", _step_refuses_cavity),
    ("Branch switching follows one vector at a multiple critical point",
     lambda: hasattr(continuation, "switch_branch")),
]


@pytest.mark.parametrize(("sentence", "holds"), PAIRS, ids=[s[:40] for s, _ in PAIRS])
def test_limitation_sentence_matches_the_code(sentence: str, holds: Callable[[], bool]) -> None:
    """Each sentence is in the section, and the code still makes it true."""
    assert sentence in _limitations(), (
        f"README 'Known limitations' no longer contains {sentence!r}: reword or remove its pair in this file")
    assert holds(), f"the code no longer makes {sentence!r} true: update README 'Known limitations' and this pair"


def test_every_rule_named_in_the_section_is_unsupported() -> None:
    """A catalog rule named in the limitations exists and is still UNSUPPORTED."""
    named = re.findall(r"rule `([a-z0-9_]+)`", _limitations())
    assert named, "the section names no catalog rule; the pattern or the README changed"
    ids = {r.id for r in catalog.RULES}
    for rule_id in named:
        assert rule_id in ids, f"README names rule {rule_id!r}, which is not in catalog.RULES"
        assert _rule(rule_id) == catalog.UNSUPPORTED, f"rule {rule_id!r} is {_rule(rule_id)}, README calls it refused"


def test_no_registered_physics_is_called_outside_study() -> None:
    """No physics that the registry builds is described as Python API only or not yet Study physics."""
    text = _limitations()
    for phrase in ("not yet `Study` physics", "Python API only", "no YAML physics"):
        assert phrase not in text, f"README 'Known limitations' says {phrase!r}; registered physics: " \
                                   f"{sorted(REGISTRY.names('physics'))}"


def test_mutation_a_lifted_limitation_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: pretend the 3-D direction block also designs the frame about the fibre; its pair must stop
    holding."""
    rules = [dataclasses.replace(r, status=catalog.SUPPORTED) if r.id == "angle_3d_symmetry" else r
             for r in catalog.RULES]
    monkeypatch.setattr(catalog, "RULES", rules)
    holds = dict(PAIRS)["the frame about the fibre is not designed (rule `angle_3d_symmetry`)"]
    assert not holds()
