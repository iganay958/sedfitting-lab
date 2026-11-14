"""Console entry point: ``mwrl-app`` starts the Streamlit lab."""
import sys
from pathlib import Path


def main():
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py")), *sys.argv[1:]]
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
