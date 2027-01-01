"""
You should NOT need to edit this file. Instead, edit inference.py to implement
your algorithm's infer_ct() and infer_mr() functions.

It is meant to run within a container.
main.py serves as the entrypoint for the docker container.

README.md explains how to test the container locally and prepare it for upload.

Any container that shows the same behaviour will do, this is purely an example of how one COULD do it.

Reference the documentation to get details on the runtime environment on the platform:
https://grand-challenge.org/documentation/runtime-environment/
"""

import json
from glob import glob
from pathlib import Path

import SimpleITK
from inference import infer_ct, infer_mr

# check if main.py is run in a docker env
cgroup = Path("/proc/self/cgroup")
exec_in_docker = (
    Path("/.dockerenv").is_file() or cgroup.is_file() and "docker" in cgroup.read_text()
)
print(f"exec_in_docker? {exec_in_docker}")
if exec_in_docker:
    # Setting correct paths for input, output and resources
    # depending on whether the algorithm is run in a docker container or locally
    INPUT_PATH = Path("/input")
    OUTPUT_PATH = Path("/output")
else:
    # for local non-docker env debugging
    INPUT_PATH = Path("./test/input/interf0")  # or interf1
    OUTPUT_PATH = Path("./test/output_local")


def run():
    # The key is a tuple of the slugs of the input sockets
    interface_key = get_interface_key()

    # Lookup the handler for this particular set of sockets (i.e. the interface)
    handler = {
        ("head-ct-angiography",): interf_ct_handler,
        ("head-mr-angiography",): interf_mr_handler,
    }[interface_key]

    # Call the handler
    # Run your prediction algorithm
    print("Running prediction algorithm...")
    return handler()


def interf_ct_handler():
    # Read the input

    input_head_ct_angiography = load_image_file(
        location=INPUT_PATH / "images/head-ct-angio",
    )

    output_seg_sitkimg = infer_ct(input_head_ct_angiography)

    # Save your output

    write_image_file(
        location=OUTPUT_PATH / "images/extended-head-angio-segmentation",
        image=output_seg_sitkimg,
    )

    return 0


def interf_mr_handler():
    # Read the input

    input_head_mr_angiography = load_image_file(
        location=INPUT_PATH / "images/head-mr-angio",
    )

    output_seg_sitkimg = infer_mr(input_head_mr_angiography)

    # Save your output

    write_image_file(
        location=OUTPUT_PATH / "images/extended-head-angio-segmentation",
        image=output_seg_sitkimg,
    )

    return 0


def get_interface_key():
    # The inputs.json is a system generated file that contains information about
    # the inputs that interface with the algorithm
    inputs = load_json_file(
        location=INPUT_PATH / "inputs.json",
    )
    socket_slugs = [sv["socket"]["slug"] for sv in inputs]
    return tuple(sorted(socket_slugs))


def load_json_file(*, location):
    # Reads a json file
    with open(location) as f:
        return json.loads(f.read())


def load_image_file(*, location):
    # Use SimpleITK to read a file
    input_file = (
        glob(str(location / "*.mha"))
        + glob(str(location / "*.nii.gz"))
        + glob(str(location / "*.nii"))
    )[0]  # There is just one file in the input folder!
    print(f"input_file = {input_file}")
    return SimpleITK.ReadImage(input_file)


def write_image_file(*, location, image):
    # Save your output
    print("Saving output...")

    location.mkdir(parents=True, exist_ok=True)

    suffix = ".mha"
    SimpleITK.WriteImage(
        image,
        location / f"output{suffix}",
        useCompression=True,
    )
    print("Done!")


if __name__ == "__main__":
    raise SystemExit(run())
