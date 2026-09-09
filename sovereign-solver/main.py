import argparse

from core.banner import print_banner
from core.repl import run


def main():
    parser = argparse.ArgumentParser(
        description="SIH26119 Optimization Solver"
    )
    args = parser.parse_args()

    print_banner()
    run()


if __name__ == "__main__":
    main()
