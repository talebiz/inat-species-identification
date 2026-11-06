"""ساخت گزارش فارسی از منبع لاتک با موتور XeLaTeX."""
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def build():
    engine = shutil.which('xelatex')
    if engine is None:
        raise SystemExit('موتور XeLaTeX در دسترس نیست. آن را نصب کنید یا فایل phase1.tex را در ویرایشگر لاتک کامپایل کنید.')

    reports = ROOT / 'reports'
    source = reports / 'phase1.tex'
    if not source.exists():
        raise FileNotFoundError(source)

    # فایل‌های کمکی در پوشهٔ موقت ساخته می‌شوند. گزارش پس از موفقیت جایگزین می‌شود.
    with tempfile.TemporaryDirectory(prefix='phase1-tex-') as directory:
        command = [
            engine,
            '-no-shell-escape',
            '-interaction=nonstopmode',
            '-halt-on-error',
            '-file-line-error',
            f'-output-directory={directory}',
            source.name,
        ]
        for _ in range(2):
            result = subprocess.run(command, cwd=reports, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError('کامپایل گزارش ناموفق بود:\n' + result.stdout[-6000:] + result.stderr[-2000:])
        generated = Path(directory) / 'phase1.pdf'
        partial = reports / 'phase1.pdf.part'
        try:
            shutil.copyfile(generated, partial)
            partial.replace(reports / 'phase1.pdf')
        finally:
            partial.unlink(missing_ok=True)
    print(reports / 'phase1.pdf')


if __name__ == '__main__':
    build()
