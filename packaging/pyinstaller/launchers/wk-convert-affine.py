import multiprocessing

multiprocessing.freeze_support()

from warpkit.scripts.convert_affine import main  # noqa: E402

main()
