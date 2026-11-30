
# How to prepare an RTK release

Check ITK's instructions and update this wiki page accordingly.

## Prepare release message

Based on previous messages (`git show tags`).

```
git log --no-merges $(git describe --tags --abbrev=0)..HEAD --pretty=format:"%h; %an; %ad: %s" >release_notes.txt
git log --no-merges $(git describe --tags --abbrev=0)..HEAD --pretty=format:"%an" | sort -u >contributors.txt
```

## Prepare repository

* Modify the RTK release number(s) in `CMakeLists.txt`,
* Modify the RTK release number, the `requires-python` and `itk` package versions in `pyproject.toml`, and the required `itk-cudacommon` version in `.github/workflows/build-test-package-python-cuda.yml`.
* Commit these changes, open a pull request and check the generated wheels before and after merging. Pull requests only build a subset of the wheels (one Python version and one CUDA version), so the wheels built after merging must also be checked. Each wheel should be less than 50 MB and should only contain the required `.dll` or `.so` files in its `*.libs` subdirectory. On Windows, the `itk/_RTKPython.pyd` file should only reference the expected libraries, in particular the CUDA ones. This can be checked by extracting it from the wheel:

    ```bash
    unzip -o -q itk_rtk_cuda*.whl 'itk/*.pyd' -d x
    objdump -p x/itk/_RTKPython.pyd | grep 'DLL Name'
    ```

* Tag the commit. Push and release via GitHub when the Python packages have been compiled and uploaded.

## Backup Doxygen documentation

```
ctest -S /home/srit/src/rtk/rtk-dashboard/russula_doxygen.cmake -V
cd /home/srit/src/rtk/RTK-website/
mv  /home/srit/src/rtk/dashboard_tests/RTK-Doxygen/Doxygen/html Doxygen250
./sync.sh
```

## Prepare website

Create news message in `RTK/news`, update `rtkindex.html` and `RTK/news/lefthand.html` accordingly.

Update page `RTK/resources/software.html`.

## Advertise

Post message on the mailing list [`rtk-users@openrtk.org`](mailto:rtk-users@openrtk.org).

## Verify binaries

Binaries will now be posted by GitHub actions when tagging the repository, simply verify that the Github action goes well and that the packages have been posted once it is over.
