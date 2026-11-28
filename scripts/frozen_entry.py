import multiprocessing
import sys

from unframe_me.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.argv[1:] == ["--smoke-test"]:
        from smoke_test import smoke_test

        smoke_test()
    else:
        main()
