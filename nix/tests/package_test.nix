{
  pkgs,
  lxAnonymizer,
  ...
}: {
  suites."package".tests = [
    {
      name = "packaged-tessdata-python-import";
      type = "script";
      script = ''
        export PYTHONPATH="${lxAnonymizer}/${pkgs.python312.sitePackages}"
        export TESSDATA_PREFIX=/nonexistent-host-tessdata
        ${pkgs.python312}/bin/python - <<'PY'
from pathlib import Path
from lx_anonymizer.ocr.tessdata import get_tessdata_path

data = Path(get_tessdata_path("deu+eng"))
assert data.is_symlink()
assert str(data.resolve()).startswith("/nix/store/")
assert (data / "deu.traineddata").stat().st_size > 0
assert (data / "eng.traineddata").stat().st_size > 0
PY
      '';
    }
    {
      name = "package-smoke";
      type = "script";
      script = ''
        export PATH="${pkgs.lib.makeBinPath [ pkgs.coreutils pkgs.gnugrep ]}"

        test -x ${lxAnonymizer}/bin/lx-anonymizer
        test -f ${lxAnonymizer}/${pkgs.python312.sitePackages}/lx_anonymizer/__init__.py

        ${lxAnonymizer}/bin/lx-anonymizer --help | grep -F "Anonymize medical images and reports"
        PYTHONPATH="${lxAnonymizer}/${pkgs.python312.sitePackages}" ${pkgs.python312}/bin/python - <<'PYTHON'
from lx_anonymizer._native import require_native_capabilities

require_native_capabilities([
    "video_process_ownership_v1",
    "frame_cleaner_run_state_v1",
    "report_reader_run_state_v1",
    "frame_pixel_analysis_v1",
    "phi_text_engine_v1",
    "dicom_deidentify_v1",
])
PYTHON
      '';
    }
    {
      name = "base-cli-missing-ocr-deps";
      type = "script";
      script = ''
        export PATH="${pkgs.lib.makeBinPath [ pkgs.coreutils pkgs.gnugrep ]}"

        set +e
        output="$(${lxAnonymizer}/bin/lx-anonymizer image input.png 2>&1)"
        status=$?
        set -e

        test "$status" -eq 2
        printf '%s\n' "$output" | grep -F "The image pipeline installation is incomplete"
      '';
    }
  ];
}
