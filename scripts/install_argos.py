"""
Download offline Argos Translate models (needs internet once).

    pip install argostranslate
    python scripts/install_argos.py en hi        # English <-> Hindi
    python scripts/install_argos.py en fr en es  # several pairs

Each pair installs both directions when available.
"""
import sys


def main(codes):
    if len(codes) < 2 or len(codes) % 2:
        raise SystemExit("Give language code pairs, e.g.: en hi en fr")
    import argostranslate.package as ap

    ap.update_package_index()
    available = ap.get_available_packages()
    pairs = [(codes[i], codes[i + 1]) for i in range(0, len(codes), 2)]
    for a, b in pairs:
        for src, tgt in ((a, b), (b, a)):
            pkg = next((p for p in available if p.from_code == src and p.to_code == tgt), None)
            if pkg is None:
                print(f"no Argos package for {src}->{tgt} (Argos may pivot through English)")
                continue
            print(f"installing {src}->{tgt} ...")
            ap.install_from_path(pkg.download())
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:])
