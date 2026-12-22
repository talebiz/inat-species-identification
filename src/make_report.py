"""ساخت گزارش فارسی از منبع لاتک با موتور XeLaTeX."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import argparse


ROOT = Path(__file__).resolve().parents[1]


def build(phase=1):
    engine = shutil.which("xelatex") or shutil.which("tectonic")
    if engine is None:
        raise SystemExit("برای ساخت گزارش XeLaTeX یا Tectonic را نصب کنید.")

    reports = ROOT / 'reports'
    source = reports / f'phase{phase}.tex'
    if not source.exists():
        raise FileNotFoundError(source)

    # فایل‌های کمکی در پوشهٔ موقت ساخته می‌شوند. گزارش پس از موفقیت جایگزین می‌شود.
    with tempfile.TemporaryDirectory(prefix=f'phase{phase}-tex-') as directory:
        if Path(engine).name == 'tectonic':
            command = [engine, '--outdir', directory, source.name]
        else:
            command = [engine, '-no-shell-escape', '-interaction=nonstopmode',
                       '-halt-on-error', '-file-line-error',
                       f'-output-directory={directory}', source.name]
        for _ in range(2):
            result = subprocess.run(command, cwd=reports, capture_output=True,
                                    encoding='utf-8', errors='replace')
            if result.returncode:
                raise RuntimeError('کامپایل گزارش ناموفق بود:\n' + result.stdout[-6000:] + result.stderr[-2000:])
        generated = Path(directory) / f'phase{phase}.pdf'
        partial = reports / f'phase{phase}.pdf.part'
        try:
            shutil.copyfile(generated, partial)
            partial.replace(reports / f'phase{phase}.pdf')
        finally:
            partial.unlink(missing_ok=True)
    print(reports / f'phase{phase}.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], default=1)
    build(parser.parse_args().phase)
