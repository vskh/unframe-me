import multiprocessing
import sys

from unframe_me.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.argv[1:] in (["--smoke-test"], ["--inference-smoke-test"]):
        from smoke_test import inference_smoke_test, smoke_test

        if sys.argv[1] == "--inference-smoke-test":
            inference_smoke_test()
        else:
            smoke_test()
    else:
        main()
