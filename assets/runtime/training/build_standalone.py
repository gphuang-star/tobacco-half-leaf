"""Build a single offline HTML from the same tested local web application."""
import argparse
from pathlib import Path


def build(root=None):
    root = Path(root) if root else Path(__file__).resolve().parent
    page = (root / "web/index.html").read_text(encoding="utf-8")
    css = (root / "web/styles.css").read_text(encoding="utf-8")
    script = (root / "web/app.js").read_text(encoding="utf-8")
    page = page.replace('<link rel="stylesheet" href="styles.css">', '<style>\n' + css + '\n</style>')
    # Public HTML contains code only, never local cached image identities or
    # masks. New photos get browser/local-service proposals when opened.
    bundle_script = "window.BUNDLED_PREANNOTATIONS={};"
    combined = bundle_script + "\n" + script
    page = page.replace('<script src="app.js"></script>', '<script>\n' + combined.replace('</script', '<\\/script') + '\n</script>')
    output = root / "病斑与反光训练标注.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(build())
