"""The committed OpenCV ground truth for ``lx-imaging`` must match installed cv2."""

from tests.imaging_cv2_fixtures import FIXTURE_PATH, render_fixtures


def test_cv2_parity_fixture_is_current() -> None:
    """Rebuild the fixture with cv2; drift means an OpenCV decision changed.

    If this fails after an OpenCV upgrade, regenerate with
    ``python -m tests.imaging_cv2_fixtures`` and run
    ``cargo test -p lx-imaging --test cv2_parity``: the Rust kernels must then
    be brought back to bit-exact parity before the change is accepted.
    """
    assert FIXTURE_PATH.read_text(encoding="utf-8") == render_fixtures()
