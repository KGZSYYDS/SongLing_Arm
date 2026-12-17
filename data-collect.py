import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from data_collect import main

    raise SystemExit(main())
