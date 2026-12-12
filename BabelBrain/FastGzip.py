"""
Faster .nii.gz writing via python-isal (Intel ISA-L).

nibabel and SimpleITK compress with single-threaded zlib, which dominates the
time to save large float volumes (that barely compress anyway). ISA-L produces
standard gzip streams readable by any tool, ~3x faster single-threaded and
~9x faster multi-threaded (300^3 float32: 2.4 s -> 0.27 s).

Two mechanisms:
  * save_nifti / write_sitk: explicit helpers for the pipeline's save call
    sites; compress with a multi-threaded ISA-L writer.
  * importing this module patches nibabel so any other `to_filename` /
    `nibabel.save` of a .gz file uses single-threaded ISA-L. (nibabel's writer
    calls tell()/seek(), which the threaded writer does not support.)

Both write with mtime=0, like nibabel, so identical data gives identical bytes
(FileManager hashes file contents to decide on reuse).

If isal is not installed, everything falls back to plain nibabel/SimpleITK.
"""
import os
import shutil
import tempfile

import numpy as np

try:
    from isal import igzip, igzip_threaded
    HAVE_ISAL = True
except ImportError:
    HAVE_ISAL = False

HAVE_ISAL = False #overwriting as it is hanging

COMPRESSLEVEL = 1  # nibabel's default; higher levels gain little on float fields


def _is_gz(path):
    return str(path).lower().endswith('.gz')


def _fortran_copy(a, block=64):
    """Fortran-ordered copy of a 3D array, transposed tile by tile so reads and writes stay in cache.
    0.2-0.3 s for a 600^3 int16 volume, about half the time of np.asfortranarray."""
    out = np.empty(a.shape, a.dtype, order='F')
    outT = out.T  # C-ordered view, axes reversed
    for i0 in range(0, a.shape[0], block):
        for j0 in range(0, a.shape[1], block):
            outT[:, j0:j0 + block, i0:i0 + block] = a[i0:i0 + block, j0:j0 + block, :].T
    return out


def _as_fortran_image(img):
    """NIfTI stores voxels in Fortran order. For a C-ordered array nibabel converts slice by slice
    with strided copies, which with numpy 2.3 takes ~10x the time of writing a Fortran-ordered array
    (600^3 int16: 4.5 s vs 0.4 s plus the copy). Same header, same affine: the file bytes are identical."""
    data = getattr(img, '_dataobj', None)
    if not isinstance(data, np.ndarray) or data.ndim != 3 or data.flags.f_contiguous or data.size < 2**20:
        return img
    return img.__class__(_fortran_copy(data), img.affine, img.header, extra=img.extra)


def save_nifti(img, path):
    """Save a nibabel image; .gz paths are compressed with multi-threaded ISA-L."""
    path = str(path)
    try:
        img = _as_fortran_image(img)
    except Exception as e:  # never let an optimization break saving
        print('FastGzip: Fortran-order conversion skipped:', e)
    if HAVE_ISAL and _is_gz(path):
        # Serialize before opening the output: the image data may still be lazily read from this same file
        # (e.g. an image loaded from `path` and saved back with a new header), and opening truncates it
        data = img.to_bytes()
        with igzip_threaded.open(path, 'wb', compresslevel=COMPRESSLEVEL, threads=-1) as f:
            f.write(data)
    else:
        img.to_filename(path)
    return path


def gzip_file(src, dst, remove_src=True):
    """Compress an existing file `src` into gzip file `dst`."""
    with open(src, 'rb') as fin, \
         igzip_threaded.open(dst, 'wb', compresslevel=COMPRESSLEVEL, threads=-1) as fout:
        shutil.copyfileobj(fin, fout, 4 * 1024 * 1024)
    if remove_src:
        os.remove(src)
    return dst


def write_sitk(img, path):
    """sitk.WriteImage replacement; .nii.gz paths are written uncompressed to a
    temporary file and then compressed with multi-threaded ISA-L."""
    import SimpleITK as sitk
    path = str(path)
    if not (HAVE_ISAL and path.lower().endswith('.nii.gz')):
        sitk.WriteImage(img, path)
        return path
    fd, tmp = tempfile.mkstemp(suffix='.nii', dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    try:
        sitk.WriteImage(img, tmp)
        gzip_file(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _install_nibabel_patch():
    from nibabel.openers import Opener, ImageOpener
    gz_read = Opener.gz_def[0]

    def _gz_open(filename, mode='rb', compresslevel=COMPRESSLEVEL, mtime=0, keep_open=False):
        if 'w' in mode:
            return igzip.IGzipFile(filename, mode, compresslevel=compresslevel, mtime=mtime)
        return gz_read(filename, mode, compresslevel=compresslevel, mtime=mtime, keep_open=keep_open)

    # ImageOpener (used by to_filename) keeps its own copy of the map
    for cls in (Opener, ImageOpener):
        cls.compress_ext_map['.gz'] = (_gz_open, Opener.gz_def[1])


if HAVE_ISAL:
    try:
        _install_nibabel_patch()
    except Exception as e:  # never let an optimization break saving
        print('FastGzip: nibabel patch not installed:', e)
