"""PyInstaller entry point for the Windows trainer GUI executable.

Kept at the repository root (outside the package) so PyInstaller bundles
the ``chimera1b`` package as a package -- relative imports inside it keep
working in the frozen executable.  Equivalent launches:
``python -m chimera1b``, ``python -m chimera1b.trainer_gui``, and the
``chimera1b-trainer-gui`` console script.
"""

from chimera1b.trainer_gui import main

if __name__ == "__main__":
    main()
