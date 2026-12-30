"""One disposable process per driver. Neither SAPIEN nor the CLI should load CUDA."""

import ctypes as c
import json
import sys


def devices(library):
    driver = c.CDLL(library)

    def call(fn, *args):
        status = getattr(driver, fn)(*args)
        if status:
            raise RuntimeError(f"{fn} returned {status}")

    call("cuInit", 0)
    count, version = c.c_int(), c.c_int()
    call("cuDeviceGetCount", c.byref(count))
    call("cuDriverGetVersion", c.byref(version))
    names = []
    for index in range(count.value):
        device, name = c.c_int(), c.create_string_buffer(256)
        call("cuDeviceGet", c.byref(device), index)
        call("cuDeviceGetName", name, len(name), device)
        names.append(name.value.decode())
    return {"library": library, "driver": version.value, "names": names}


if __name__ == "__main__":
    print(json.dumps(devices(sys.argv[1])))
